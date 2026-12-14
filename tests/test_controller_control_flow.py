import asyncio
import math
import time
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from explore_skill.controller import ExploreController, TaskHandle


def _map_msg(pockets=((20, 60), (70, 60))):
    """OccupancyGrid-like message: a free 10 m room at 0.1 m/cell with a
    1 m unknown pocket, one frontier cluster, at each (row, column)."""
    data = np.zeros((100, 100), dtype=np.int8)
    for y, x in pockets:
        data[y:y + 10, x:x + 10] = -1
    origin = SimpleNamespace(position=SimpleNamespace(x=0.0, y=0.0))
    info = SimpleNamespace(width=100, height=100, resolution=0.1,
                           origin=origin)
    return SimpleNamespace(info=info, data=data.tobytes())


# World centres of the two default pockets (data[60:70, 20:30] and
# data[60:70, 70:80]: x = column * 0.1, y = row * 0.1), for identifying
# which cluster a goal belongs to.
_POCKET_CENTERS = ((6.5, 2.5), (6.5, 7.5))


def _cluster_of(point) -> int:
    """Which pocket's cluster the goal point belongs to."""
    x, y = point[0], point[1]
    return min(range(len(_POCKET_CENTERS)),
               key=lambda i: (_POCKET_CENTERS[i][0] - x) ** 2
               + (_POCKET_CENTERS[i][1] - y) ** 2)


def _near(a, b) -> float:
    """Euclidean distance between two (x, y) points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


class ExploreControlFlowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.controller = ExploreController(
            map_topic="/map",
            nav_navigate_endpoint="http://127.0.0.1:1/mcp/",
            nav_status_endpoint="http://127.0.0.1:1/mcp/",
            nav_cancel_endpoint="http://127.0.0.1:1/mcp/",
            nav_get_speed_limit_endpoint="http://127.0.0.1:1/mcp/",
            nav_set_speed_limit_endpoint="http://127.0.0.1:1/mcp/",
        )
        self.speed_state = {
            "available": True,
            "max_linear_speed_mps": 0.4,
            "min_percentage": 20.0,
            "effective_percentage": 75.0,
            "effective_linear_speed_mps": 0.3,
            "scope": "session",
        }
        self.speed_events = []
        self.controller._mcp_call_sync = self._speed_rpc
        self.controller._latest_pose_xyyaw = (1.0, 2.0, 0.0)
        self.controller._latest_map = object()
        # Saturation no longer ends a task that has tried every frontier,
        # so a loop-driven test with a mock map that never grows runs until
        # this window closes it (real time, hence small).
        self.controller.NO_PROGRESS_TIMEOUT_S = 1.0

    def _speed_rpc(self, tool, args, **_):
        if tool == "get_speed_limit":
            self.speed_events.append((tool, dict(self.speed_state)))
            return dict(self.speed_state)
        if tool == "set_speed_limit":
            percentage = float(args["percentage"])
            self.speed_state["effective_percentage"] = percentage
            self.speed_state["effective_linear_speed_mps"] = (
                self.speed_state["max_linear_speed_mps"] * percentage / 100.0)
            self.speed_events.append((tool, dict(args)))
            return {
                "accepted": True,
                "effective_percentage": percentage,
                "effective_linear_speed_mps": self.speed_state[
                    "effective_linear_speed_mps"],
                "scope": "session",
            }
        return {}

    def _handle(self, legs: int = 0) -> TaskHandle:
        return TaskHandle(
            task_id="test", started_at=time.time(), timeout_s=60.0,
            max_speed_m_s=0.1, legs_completed=legs,
        )

    def test_a_failure_in_the_task_ends_it_with_an_error(self) -> None:
        """A dead thread would leave the task exploring for good."""
        handle = self._handle()
        self.controller._explore = lambda h: 1 / 0
        self.controller._run_task(handle)
        self.assertEqual(handle.state, "error")
        self.assertIn("ZeroDivisionError", handle.detail)
        self.assertIsNone(handle.nav_speed_previous_percentage)
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)

    def test_where_it_has_been_follows_the_map_when_its_origin_moves(self) -> None:
        """A growing SLAM map moves its origin; the cells marked visited
        must stay where the robot was, not shift with the old indices."""
        from explore_skill.frontier import GridView
        self.controller._visited_xy = {(5, 10)}            # (1.0, 2.0) m
        for ox in (0.0, -4.0):
            gv = GridView(data=np.zeros((100, 160), dtype=np.int8), resolution=0.05,
                          origin_x=ox, origin_y=0.0, width=160, height=100)
            cells = self.controller._visited_cells(gv, self.controller._visited_xy)
            xs = [gv.cell_to_world(cx, cy)[0] for cx, cy in cells]
            self.assertLess(abs(min(xs) - 1.0 + self.controller.VISITED_RADIUS_M), 0.1)
            self.assertLess(abs(max(xs) - 1.0 - self.controller.VISITED_RADIUS_M), 0.1)

    def test_a_costmap_is_used_only_while_it_keeps_coming(self) -> None:
        gv, sent = object(), []
        cm = SimpleNamespace(header=SimpleNamespace(frame_id="map"))
        self.controller._latest_costmap = cm
        with patch("explore_skill.frontier.overlay_lethal", lambda g, c, tf: sent.append(c) or "with"):
            self.controller._costmap_received = time.monotonic()
            self.assertEqual(self.controller._with_costmap(gv, SimpleNamespace(header=SimpleNamespace(frame_id="map"))), "with")
            self.controller._costmap_received = time.monotonic() - 10
            self.assertIs(self.controller._with_costmap(gv, SimpleNamespace(header=SimpleNamespace(frame_id="map"))), gv)

    def test_navigation_timeout_cancels_the_accepted_run(self) -> None:
        calls = []
        cancel_requested = False

        def rpc(tool, args, **_):
            nonlocal cancel_requested
            calls.append((tool, args))
            if tool in ("get_speed_limit", "set_speed_limit"):
                return self._speed_rpc(tool, args)
            if tool == "navigate":
                return {"accepted": True, "run_id": "run-42"}
            if tool == "status":
                return {"known": True,
                        "state": "CANCELED" if cancel_requested else "RUNNING"}
            if tool == "cancel":
                cancel_requested = True
                return {"accepted": True}
            return {}

        self.controller._mcp_call_sync = rpc
        self.controller.NAV_POLL_PERIOD_S = 0.001
        handle = self._handle()
        self.controller._prepare_nav_speed_limit(handle)
        ok, detail = self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=0.003,
            cancel_evt=handle,
        )

        self.assertFalse(ok)
        self.assertEqual(detail, "leg timeout (Nav2 terminal: CANCELED)")
        self.assertIn(("cancel", {"run_id": "run-42"}), calls)
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)

    def test_navigation_cancel_request_cancels_the_accepted_run(self) -> None:
        calls = []
        status_count = 0

        def rpc(tool, args, **_):
            nonlocal status_count
            calls.append((tool, args))
            if tool in ("get_speed_limit", "set_speed_limit"):
                return self._speed_rpc(tool, args)
            if tool == "navigate":
                handle.cancel_requested = True
                return {"accepted": True, "run_id": "run-7"}
            if tool == "status":
                status_count += 1
                state = "CANCELED" if status_count == 3 else "RUNNING"
                calls[-1] = (tool, args, state)
                return {"known": True, "state": state}
            if tool == "cancel":
                return {"accepted": True}
            return {}

        handle = self._handle()
        self.controller._prepare_nav_speed_limit(handle)
        self.controller._mcp_call_sync = rpc
        ok, detail = self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle,
        )

        self.assertFalse(ok)
        self.assertEqual(detail, "canceled during nav (Nav2 terminal: CANCELED)")
        self.assertIn(("cancel", {"run_id": "run-7"}), calls)
        cancel_index = next(i for i, call in enumerate(calls) if call[0] == "cancel")
        terminal_index = next(
            i for i, call in enumerate(calls)
            if call[0] == "status" and len(call) == 3
            and call[2] == "CANCELED")
        restore_index = next(
            i for i, call in enumerate(calls)
            if i > cancel_index and call[0] == "set_speed_limit"
            and call[1]["percentage"] == 75.0)
        self.assertLess(cancel_index, terminal_index)
        self.assertLess(terminal_index, restore_index)

    def test_explicit_navigation_rejection_restores_the_prior_speed_limit(self) -> None:
        calls = []

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool in ("get_speed_limit", "set_speed_limit"):
                return self._speed_rpc(tool, args)
            if tool == "navigate":
                return {"accepted": False, "detail": "goal rejected"}
            return {}

        self.controller._mcp_call_sync = rpc
        handle = self._handle()
        self.controller._prepare_nav_speed_limit(handle)
        ok, detail = self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle,
        )

        self.assertFalse(ok)
        self.assertIn("goal rejected", detail)
        self.assertIsNone(handle.active_nav_run_id)
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)
        self.assertFalse(any(tool in ("status", "cancel") for tool, _ in calls))

    def _run_with_nav(self, nav, map_msg=None, pose=(5.0, 5.0, 0.0),
                      timeout_s=None):
        self.controller._latest_map = map_msg or _map_msg()
        self.controller._latest_pose_xyyaw = pose
        self.controller.LOOP_QUIET_PERIOD_S = 0.0
        self.controller._nav_navigate_blocking = nav
        handle = self._handle()
        if timeout_s is not None:
            handle.timeout_s = timeout_s
        self.controller._task = handle
        self.controller._run_task(handle)
        return handle

    def test_failed_frontier_is_not_retried(self) -> None:
        goals = []

        def nav(x, y, *, yaw, timeout_s, cancel_evt):
            goals.append((x, y, yaw))
            return False, "nav terminal: FAILED"

        handle = self._run_with_nav(nav)

        self.assertEqual(len(goals), 2)
        (ax, ay, _), (bx, by, _) = goals
        self.assertGreater(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5, 1.0)
        # Both frontiers failed: nothing reachable is left, so the task
        # saturates without turning in place.
        self.assertEqual(handle.state, "done")
        self.assertIn("no reachable frontier left", handle.detail)
        self.assertIn("2 failed goals", handle.detail)

    def test_a_run_that_reached_frontiers_is_done_despite_one_failure(self) -> None:
        """The failed frontier is never retried, and the reached one keeps
        being re-approached (saturation rescans) until the map stops
        growing."""
        goals = []

        def nav(x, y, *, yaw, timeout_s, cancel_evt):
            goals.append((x, y))
            if len(goals) == 1:
                return False, "nav terminal: FAILED"
            return True, "nav terminal: SUCCEEDED"

        handle = self._run_with_nav(nav)

        # fail, visit, close look, then at least one saturation re-drive
        self.assertGreaterEqual(len(goals), 4)
        # The rescan re-drives the reached cluster, not the failed one.
        self.assertLess(_near(goals[3], goals[1]), 1.0)
        self.assertGreater(_near(goals[3], goals[0]), 1.0)
        self.assertEqual(len(handle.failed_targets), 1)
        self.assertEqual(handle.state, "done")
        self.assertIn("not grown", handle.detail)
        self.assertGreaterEqual(handle.rescans, 1)

    def test_nav_failures_do_not_end_the_task(self) -> None:
        """Every leg failing is not a reason to give up: each failure only
        blacklists its frontier. The old 5-legs-in-a-row circuit breaker
        abandoned reachable area whenever one degraded patch of the map
        produced a burst of rejections; only no frontier left, a map that
        stops growing, or the deadline ends the task."""
        legs = []

        def nav(x, y, *, yaw, timeout_s, cancel_evt):
            # Every frontier is unreachable, and there are always new
            # ones: forget earlier failures so a fresh target exists.
            cancel_evt.failed_targets.clear()
            if (x, y) != (5.0, 5.0):          # not a sweep at the pose
                legs.append((x, y))
            return False, "nav terminal: FAILED"

        # Deadline first: the 2 s ceiling must end the task, not the
        # setUp's 1 s no-growth window.
        self.controller.NO_PROGRESS_TIMEOUT_S = 5.0
        handle = self._run_with_nav(nav, timeout_s=2.0)

        # Well past the old breaker's 5, and the deadline ended the task,
        # not the failure count.
        self.assertGreater(len(legs), 5)
        self.assertEqual(handle.state, "timeout")
        self.assertNotIn("in a row", handle.detail)

    def test_a_stuck_leg_is_canceled_before_its_timeout(self) -> None:
        """The hand driver's stuck watch: a leg that gains 0.15 m in 20 s
        is canceled, so nav2's in-place recovery cycling cannot burn the
        leg's whole timeout smearing the map."""
        calls = []

        def rpc(tool, args, **kwargs):
            calls.append((tool, args))
            if tool == "navigate":
                return {"accepted": True, "run_id": "run-9"}
            if tool == "status":
                canceled = any(t == "cancel" for t, _ in calls)
                return {"state": "CANCELED" if canceled else "RUNNING"}
            return {"accepted": True}

        self.controller._mcp_call_sync = rpc
        self.controller.NAV_POLL_PERIOD_S = 0.001
        with patch.object(ExploreController, "STUCK_WINDOW_S", 0.02), \
             patch.object(ExploreController, "_apply_nav_speed_limit",
                          lambda self, handle: None), \
             patch.object(ExploreController, "_restore_nav_speed_limit",
                          lambda self, handle: None):
            ok, detail = self.controller._nav_navigate_blocking(
                1.0, 2.0, yaw=None, timeout_s=1.0,
                cancel_evt=self._handle(),
            )

        self.assertFalse(ok)
        self.assertIn("stuck", detail)
        self.assertIn(("cancel", {"run_id": "run-9"}), calls)

    def _view_for_sweep(self):
        """A view with frontiers no goal can satisfy: keep-out circles
        cover both pockets, so every candidate is rejected and the only
        moves left are sweeps."""
        self.controller._keepout_circles = lambda: [
            (6.5, 2.5, 50.0), (6.5, 7.5, 50.0)]
        self.controller._latest_map = _map_msg()
        self.controller._latest_pose_xyyaw = (5.0, 5.0, 0.0)
        handle = self._handle()
        self.controller._task = handle
        return handle, self.controller._observe(handle)

    def test_sweep_interval_throttles_the_in_place_scan(self) -> None:
        """With sweep_min_interval_s set, a sweep inside the window waits
        instead of turning; past the window it sweeps again."""
        handle, view = self._view_for_sweep()
        handle.empty_sweeps = 1
        self.controller.sweep_min_interval_s = 3600.0

        handle.last_sweep_t = time.time()
        step = self.controller._next_step(handle, view)
        self.assertTrue(step.wait)
        self.assertFalse(step.sweep)
        self.assertEqual(handle.empty_sweeps, 1)   # a wait is not a sweep

        handle.last_sweep_t = time.time() - 3601.0
        step = self.controller._next_step(handle, view)
        self.assertTrue(step.sweep)

    def test_running_out_of_sweeps_ends_the_task_done(self) -> None:
        """Two full in-place scans and still no goal the clearance gate
        accepts is saturation (nothing reachable), not an error."""
        handle, view = self._view_for_sweep()
        handle.empty_sweeps = self.controller.MAX_EMPTY_SWEEPS

        step = self.controller._next_step(handle, view)

        self.assertIsNotNone(step.end)
        self.assertEqual(step.end[0], "done")
        self.assertIn("no reachable frontier", step.end[1])

    def test_a_frontier_still_there_after_a_visit_is_not_revisited(self) -> None:
        """Navigation succeeds but the map never changes (glass, or open
        space past the lidar's range). Within one pass each cluster is
        visited once and close-looked once, not hammered; only once every
        frontier has been tried does saturation re-approach them."""
        goals = []

        def nav(x, y, *, yaw, timeout_s, cancel_evt):
            goals.append((x, y))
            return True, "nav terminal: SUCCEEDED"

        handle = self._run_with_nav(nav)

        # Each frontier once, then once more from as close as the robot
        # fits — and not a third time until the rescan.
        self.assertEqual(sorted(Counter(_cluster_of(g) for g in goals[:4])
                                .values()), [2, 2])
        self.assertGreater(len(goals), 4)     # the rescan drives again
        self.assertEqual(handle.state, "done")
        self.assertIn("not grown", handle.detail)
        self.assertGreaterEqual(handle.rescans, 1)

    def test_a_map_without_frontiers_is_done_without_moving(self) -> None:
        goals = []

        def nav(x, y, *, yaw, timeout_s, cancel_evt):
            goals.append((x, y))
            return True, "nav terminal: SUCCEEDED"

        handle = self._run_with_nav(nav, _map_msg(pockets=()))

        self.assertEqual(goals, [])
        self.assertEqual(handle.state, "done")

    def test_legs_face_the_frontier(self) -> None:
        sent = []

        def nav(x, y, *, yaw, timeout_s, cancel_evt):
            sent.append((x, y, yaw, cancel_evt.last_target_xy))
            return True, "nav terminal: SUCCEEDED"

        self._run_with_nav(nav)

        self.assertTrue(sent)
        for x, y, yaw, (fx, fy) in sent:
            self.assertIsNotNone(yaw)
            if math.hypot(fx - x, fy - y) > 0.1:   # a close look sits on it
                self.assertAlmostEqual(yaw, math.atan2(fy - y, fx - x),
                                       places=6)

    def test_a_frontier_out_of_local_range_is_still_explored(self) -> None:
        """The local radius is a preference: with nothing nearer, a far
        frontier is the next goal."""
        goals = []

        def nav(x, y, *, yaw, timeout_s, cancel_evt):
            goals.append((x, y))
            return True, "nav terminal: SUCCEEDED"

        self._run_with_nav(nav, _map_msg(pockets=((85, 85),)),
                           pose=(1.0, 1.0, 0.0))

        self.assertGreaterEqual(len(goals), 1)
        self.assertGreater(math.hypot(goals[0][0] - 1.0, goals[0][1] - 1.0),
                           self.controller.MAX_FRONTIER_DISTANCE_M)

    def test_a_long_leg_gets_time_for_its_length(self) -> None:
        legs = []

        def nav(x, y, *, yaw, timeout_s, cancel_evt):
            legs.append((x, y, timeout_s))
            return True, "nav terminal: SUCCEEDED"

        self.controller.NAV_GOAL_TIMEOUT_S = 10.0
        self._run_with_nav(nav, _map_msg(pockets=((85, 85),)),
                           pose=(1.0, 1.0, 0.0), timeout_s=3600.0)

        x, y, timeout_s = legs[0]
        # The path is searched from the robot's cell, so it can be a little
        # shorter than the straight line from the exact pose.
        self.assertGreater(timeout_s, 0.95 *
                           self.controller.LEG_TIMEOUT_PER_M_S *
                           math.hypot(x - 1.0, y - 1.0))

    def test_a_hung_mcp_call_times_out(self) -> None:
        from explore_skill import controller as ctl

        async def hang(tool, args):
            await asyncio.sleep(60)

        del self.controller._mcp_call_sync
        self.controller._mcp_call = hang
        with patch.object(ctl, "MCP_CALL_TIMEOUT_S", 0.05):
            started = time.time()
            self.assertEqual(self.controller._mcp_call_sync("status", {}), {})

            async def handler():
                return self.controller._mcp_call_sync("cancel", {})

            self.assertEqual(asyncio.run(handler()), {})
        self.assertLess(time.time() - started, 5.0)

    def test_a_call_that_ignores_cancellation_is_abandoned_at_its_timeout(self) -> None:
        async def stubborn(tool, args):
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                await asyncio.sleep(2)

        del self.controller._mcp_call_sync
        self.controller._mcp_call = stubborn
        started = time.monotonic()
        self.assertEqual(
            self.controller._mcp_call_sync("status", {}, timeout_s=0.05), {})
        self.assertLess(time.monotonic() - started, 1.0)

    def test_cancel_wait_deadline_bounds_every_call(self) -> None:
        self.controller.NAV_CANCEL_WAIT_S = 0.3
        self.controller.NAV_POLL_PERIOD_S = 0.01
        budgets = []

        def rpc(tool, args, timeout_s=None):
            budgets.append((tool, timeout_s))
            if tool == "cancel":
                return {"accepted": True}
            if tool == "status":
                time.sleep(min(timeout_s, 0.1))
                return {"state": "RUNNING"}
            return {}

        self.controller._mcp_call_sync = rpc
        started = time.monotonic()
        with self.assertRaisesRegex(Exception, "remained active or unconfirmed"):
            self.controller._cancel_nav_run_and_wait("run-slow", self._handle())
        self.assertLess(time.monotonic() - started, 0.6)
        self.assertEqual(budgets[0][0], "status")
        self.assertEqual(budgets[1][0], "cancel")
        self.assertTrue(all(b is not None and b <= 0.3 for _, b in budgets))
        self.assertLess(budgets[-1][1], budgets[0][1])

    def test_mcp_call_works_inside_a_running_event_loop(self) -> None:
        async def fake_call(tool, args):
            return {"tool": tool, "args": args}

        del self.controller._mcp_call_sync
        self.controller._mcp_call = fake_call

        async def handler():
            return self.controller._mcp_call_sync("cancel", {"run_id": ""})

        self.assertEqual(asyncio.run(handler()),
                         {"tool": "cancel", "args": {"run_id": ""}})

    def test_speed_cap_is_set_before_navigate_and_restored_after_success(self) -> None:
        calls = []

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool == "navigate":
                calls[-1] = (
                    tool,
                    self.speed_state["effective_percentage"],
                    self.speed_state["effective_linear_speed_mps"],
                )
                return {"accepted": True, "run_id": "run-speed"}
            if tool == "status":
                return {"known": True, "state": "SUCCEEDED"}
            return self._speed_rpc(tool, args)

        self.controller._mcp_call_sync = rpc
        handle = self._handle()
        self.controller._prepare_nav_speed_limit(handle)
        ok, _ = self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle,
        )

        self.assertTrue(ok)
        tool_names = [call[0] for call in calls]
        navigate_index = tool_names.index("navigate")
        preceding_speed_set = calls[navigate_index - 1]
        self.assertEqual(preceding_speed_set[0], "set_speed_limit")
        self.assertEqual(preceding_speed_set[1]["percentage"], 25.0)
        self.assertTrue(preceding_speed_set[1]["persist"])
        self.assertEqual(calls[navigate_index][1], 25.0)
        self.assertLessEqual(calls[navigate_index][2], handle.max_speed_m_s)
        restore = calls[-1]
        self.assertEqual(restore[0], "set_speed_limit")
        self.assertEqual(restore[1]["percentage"], 75.0)
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)

    def test_speed_session_is_restored_for_every_navigation_terminal_state(self) -> None:
        for state in ("SUCCEEDED", "FAILED", "CANCELED", "TIMEOUT"):
            with self.subTest(state=state):
                self.speed_state["effective_percentage"] = 75.0
                calls = []

                def rpc(tool, args, **_):
                    calls.append((tool, args))
                    if tool == "navigate":
                        return {"accepted": True, "run_id": "run-speed"}
                    if tool == "status":
                        return {"known": True, "state": state}
                    return self._speed_rpc(tool, args)

                self.controller._mcp_call_sync = rpc
                handle = self._handle()
                self.controller._prepare_nav_speed_limit(handle)
                ok, _ = self.controller._nav_navigate_blocking(
                    1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle,
                )

                self.assertEqual(ok, state == "SUCCEEDED")
                self.assertEqual(self.speed_state["effective_percentage"], 75.0)
                self.assertEqual(calls[-1][0], "set_speed_limit")
                self.assertEqual(calls[-1][1]["percentage"], 75.0)
                self.assertTrue(calls[-1][1]["persist"])
                self.assertEqual(calls[-1][1]["run_id"], "")

    def test_speed_session_is_restored_when_navigation_processing_raises(self) -> None:
        calls = []
        status_count = 0

        def rpc(tool, args, **_):
            nonlocal status_count
            calls.append((tool, args))
            if tool == "navigate":
                return {"accepted": True, "run_id": "run-error"}
            if tool in ("get_speed_limit", "set_speed_limit"):
                return self._speed_rpc(tool, args)
            if tool == "status":
                status_count += 1
                state = "CANCELED" if status_count == 2 else "RUNNING"
                return {"known": True, "state": state}
            if tool == "cancel":
                return {"accepted": True}
            return {}

        def fail_costmap(x, y):
            raise ValueError("costmap processing failed")

        self.controller._mcp_call_sync = rpc
        self.controller._goal_blocked = fail_costmap
        handle = self._handle()
        self.controller._prepare_nav_speed_limit(handle)
        with self.assertRaisesRegex(ValueError, "costmap processing failed"):
            self.controller._nav_navigate_blocking(
                1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle,
            )

        self.assertEqual(self.speed_state["effective_percentage"], 75.0)
        self.assertIn(("cancel", {"run_id": "run-error"}), calls)
        self.assertEqual(calls[-1][0], "set_speed_limit")
        self.assertEqual(calls[-1][1]["percentage"], 75.0)

    def test_task_exception_cancels_accepted_run_before_restoring_speed(self) -> None:
        calls = []
        cancel_requested = False

        def rpc(tool, args, **_):
            nonlocal cancel_requested
            calls.append((tool, args))
            if tool in ("get_speed_limit", "set_speed_limit"):
                return self._speed_rpc(tool, args)
            if tool == "navigate":
                return {"accepted": True, "run_id": "run-unexpected-error"}
            if tool == "status":
                state = "CANCELED" if cancel_requested else "RUNNING"
                calls[-1] = (tool, args, state)
                return {"known": True, "state": state}
            if tool == "cancel":
                cancel_requested = True
                return {"accepted": True}
            return {}

        real_sleep = time.sleep
        sleep_calls = 0

        def fail_first_sleep(seconds):
            nonlocal sleep_calls
            sleep_calls += 1
            if sleep_calls == 1:
                raise RuntimeError("unexpected navigation-loop failure")
            real_sleep(min(seconds, 0.001))

        self.controller._mcp_call_sync = rpc
        self.controller._explore = lambda handle: self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle)
        handle = self._handle()
        with patch("explore_skill.controller.time.sleep", fail_first_sleep):
            self.controller._run_task(handle)

        self.assertEqual(handle.state, "error")
        self.assertIn("unexpected navigation-loop failure", handle.detail)
        self.assertIsNone(handle.active_nav_run_id)
        self.assertIsNone(handle.nav_speed_previous_percentage)
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)
        cancel_index = next(i for i, call in enumerate(calls)
                            if call[0] == "cancel")
        terminal_index = next(i for i, call in enumerate(calls)
                              if call[0] == "status" and len(call) == 3
                              and call[2] == "CANCELED")
        restore_index = next(i for i, call in enumerate(calls)
                             if i > terminal_index
                             and call[0] == "set_speed_limit"
                             and call[1]["percentage"] == 75.0)
        self.assertLess(cancel_index, terminal_index)
        self.assertLess(terminal_index, restore_index)

    def test_nav_speed_float_rounding_with_realistic_ratio_is_accepted(self) -> None:
        self.speed_state["max_linear_speed_mps"] = 0.26
        self.speed_state["effective_linear_speed_mps"] = 0.208
        calls = []

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool == "navigate":
                calls[-1] = (tool, self.speed_state["effective_linear_speed_mps"])
                return {"accepted": True, "run_id": "run-float"}
            if tool == "status":
                return {"known": True, "state": "SUCCEEDED"}
            if tool == "set_speed_limit" and args["percentage"] < 75.0:
                self.speed_state["effective_percentage"] = 57.692308
                self.speed_state["effective_linear_speed_mps"] = 0.1500000008
                return {
                    "accepted": True,
                    "effective_percentage": 57.692308,
                    "effective_linear_speed_mps": 0.1500000008,
                    "scope": "session",
                }
            return self._speed_rpc(tool, args)

        self.controller._mcp_call_sync = rpc
        handle = self._handle()
        handle.max_speed_m_s = 0.15
        self.controller._prepare_nav_speed_limit(handle)
        ok, _ = self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle,
        )

        self.assertTrue(ok)
        navigate_index = next(i for i, call in enumerate(calls)
                              if call[0] == "navigate")
        self.assertAlmostEqual(calls[navigate_index - 1][1]["percentage"],
                               100.0 * 0.15 / 0.26, places=5)
        self.assertLessEqual(calls[navigate_index][1], 0.15 + 1.5e-9)
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)

    def _run_task_with_pending_cancel(self, cancel_accepted):
        calls = []
        self.controller.NAV_CANCEL_WAIT_S = 0.003
        self.controller.NAV_POLL_PERIOD_S = 0.001

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool in ("get_speed_limit", "set_speed_limit"):
                return self._speed_rpc(tool, args)
            if tool == "navigate":
                return {"accepted": True, "run_id": "run-pending"}
            if tool == "status":
                return {"known": True, "state": "RUNNING"}
            if tool == "cancel":
                return {"accepted": cancel_accepted,
                        "detail": "test cancellation response"}
            return {}

        self.controller._mcp_call_sync = rpc
        self.controller._explore = lambda handle: self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=0.0, cancel_evt=handle)
        handle = self._handle()
        self.controller._run_task(handle)
        return handle, calls

    def test_unaccepted_cancel_fails_task_and_retains_speed_cap(self) -> None:
        handle, calls = self._run_task_with_pending_cancel(cancel_accepted=False)

        self.assertEqual(handle.state, "error")
        self.assertIn("did not accept cancellation", handle.detail)
        self.assertEqual(handle.active_nav_run_id, "run-pending")
        self.assertEqual(handle.nav_speed_previous_percentage, 75.0)
        self.assertEqual(self.speed_state["effective_percentage"], 25.0)
        self.assertFalse(any(tool == "set_speed_limit" and args["percentage"] == 75.0
                             for tool, args in calls))

    def test_cancel_timeout_fails_task_and_retains_speed_cap(self) -> None:
        handle, calls = self._run_task_with_pending_cancel(cancel_accepted=True)

        self.assertEqual(handle.state, "error")
        self.assertIn("remained active or unconfirmed", handle.detail)
        self.assertEqual(handle.active_nav_run_id, "run-pending")
        self.assertEqual(handle.nav_speed_previous_percentage, 75.0)
        self.assertEqual(self.speed_state["effective_percentage"], 25.0)
        self.assertFalse(any(tool == "set_speed_limit" and args["percentage"] == 75.0
                             for tool, args in calls))

    def test_accepted_goal_without_run_id_fails_without_latest_fallback(self) -> None:
        calls = []

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool in ("get_speed_limit", "set_speed_limit"):
                return self._speed_rpc(tool, args)
            if tool == "navigate":
                return {"accepted": True, "run_id": ""}
            if tool == "status":
                return {"known": True, "state": "SUCCEEDED"}
            if tool == "cancel":
                return {"accepted": True}
            return {}

        self.controller._mcp_call_sync = rpc
        self.controller._explore = lambda handle: self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle)
        handle = self._handle()
        self.controller._task = handle
        self.controller._run_task(handle)

        self.assertEqual(handle.state, "error")
        self.assertIn("without a non-empty run_id", handle.detail)
        self.assertEqual(handle.active_nav_run_id, "")
        self.assertEqual(handle.nav_speed_previous_percentage, 75.0)
        self.assertEqual(self.speed_state["effective_percentage"], 25.0)
        self.assertFalse(any(tool in ("status", "cancel") for tool, _ in calls))
        with self.assertRaisesRegex(RuntimeError, "previous Nav2 goal may still be active"):
            self.controller.start(
                area_hint="", timeout_s=60.0, max_speed_m_s=0.1)

    def test_unknown_navigate_result_fails_closed_and_retains_speed_cap(self) -> None:
        calls = []

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool in ("get_speed_limit", "set_speed_limit"):
                return self._speed_rpc(tool, args)
            if tool == "navigate":
                return {}  # transport/decode failures also arrive as an empty result
            return {}

        self.controller._mcp_call_sync = rpc
        self.controller._explore = lambda handle: self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle)
        handle = self._handle()
        self.controller._task = handle
        self.controller._run_task(handle)

        self.assertEqual(handle.state, "error")
        self.assertIn("did not confirm acceptance", handle.detail)
        self.assertEqual(handle.active_nav_run_id, "")
        self.assertEqual(handle.nav_speed_previous_percentage, 75.0)
        self.assertEqual(self.speed_state["effective_percentage"], 25.0)
        self.assertFalse(any(tool in ("status", "cancel") for tool, _ in calls))
        with self.assertRaisesRegex(RuntimeError, "previous Nav2 goal may still be active"):
            self.controller.start(
                area_hint="", timeout_s=60.0, max_speed_m_s=0.1)

    def test_invalid_acceptance_with_run_id_cancels_that_exact_run(self) -> None:
        calls = []
        cancel_requested = False

        def rpc(tool, args, **_):
            nonlocal cancel_requested
            calls.append((tool, args))
            if tool in ("get_speed_limit", "set_speed_limit"):
                return self._speed_rpc(tool, args)
            if tool == "navigate":
                return {"accepted": "true", "run_id": "run-unconfirmed"}
            if tool == "status":
                state = "CANCELED" if cancel_requested else "RUNNING"
                calls[-1] = (tool, args, state)
                return {"known": True, "state": state}
            if tool == "cancel":
                cancel_requested = True
                return {"accepted": True}
            return {}

        self.controller._mcp_call_sync = rpc
        self.controller._explore = lambda handle: self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle)
        handle = self._handle()
        self.controller._task = handle
        self.controller._run_task(handle)

        self.assertEqual(handle.state, "error")
        self.assertIn("did not confirm acceptance", handle.detail)
        self.assertIsNone(handle.active_nav_run_id)
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)
        cancel_index = next(i for i, call in enumerate(calls)
                            if call[0] == "cancel")
        self.assertEqual(calls[cancel_index][1], {"run_id": "run-unconfirmed"})
        self.assertFalse(any(call[0] in ("status", "cancel")
                             and call[1].get("run_id") == ""
                             for call in calls))

    def test_failed_speed_restore_blocks_starting_another_exploration(self) -> None:
        calls = []

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool == "get_speed_limit":
                return self._speed_rpc(tool, args)
            if tool == "set_speed_limit":
                if args["percentage"] < 75.0:
                    return self._speed_rpc(tool, args)
                return {"accepted": False, "detail": "restore unavailable"}
            if tool == "navigate":
                return {"accepted": True, "run_id": "run-restore-failure"}
            if tool == "status":
                return {"known": True, "state": "SUCCEEDED"}
            return {}

        self.controller._mcp_call_sync = rpc
        self.controller._explore = lambda handle: self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle)
        handle = self._handle()
        self.controller._task = handle
        self.controller._run_task(handle)

        self.assertEqual(handle.state, "error")
        self.assertIn("did not confirm restoration", handle.detail)
        self.assertEqual(handle.nav_speed_previous_percentage, 75.0)
        self.assertEqual(self.speed_state["effective_percentage"], 25.0)
        restore_calls = [call for call in calls
                         if call[0] == "set_speed_limit"
                         and call[1]["percentage"] == 75.0]
        self.assertEqual(len(restore_calls), 4)
        with self.assertRaisesRegex(RuntimeError, "restore the prior Nav2 session"):
            self.controller.start(
                area_hint="", timeout_s=60.0, max_speed_m_s=0.1)

        # While the provider still refuses, cancel() reports the failure.
        ok, message = self.controller.cancel(None)
        self.assertFalse(ok)
        self.assertIn("did not confirm restoration", message)
        self.assertEqual(handle.nav_speed_previous_percentage, 75.0)

        # Once it recovers, cancel() retries the restore and unblocks start().
        self.controller._mcp_call_sync = self._speed_rpc
        ok, message = self.controller.cancel(None)
        self.assertTrue(ok)
        self.assertIn("session speed limit restored", message)
        self.assertIsNone(handle.nav_speed_previous_percentage)
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)

    def test_cancel_cancels_the_tracked_nav_run_immediately(self) -> None:
        calls = []
        self.controller._mcp_call_sync = (
            lambda tool, args, **_: calls.append((tool, args)) or {})
        handle = self._handle()
        handle.active_nav_run_id = "run-live"
        self.controller._task = handle
        ok, message = self.controller.cancel(None)

        self.assertTrue(ok)
        self.assertEqual(message, "cancel requested for test")
        self.assertTrue(handle.cancel_requested)
        self.assertIn(("cancel", {"run_id": "run-live"}), calls)

    def test_cancel_of_a_finished_task_still_cancels_the_leftover_run(self) -> None:
        calls = []
        status_count = 0

        def rpc(tool, args, **_):
            nonlocal status_count
            calls.append((tool, args))
            if tool in ("get_speed_limit", "set_speed_limit"):
                return self._speed_rpc(tool, args)
            if tool == "status":
                status_count += 1
                return ({"state": "RUNNING"} if status_count == 1
                        else {"state": "CANCELED"})
            if tool == "cancel":
                return {"accepted": True}
            return {}

        handle = self._handle()
        handle.state = "error"
        handle.active_nav_run_id = "run-leftover"
        handle.nav_speed_previous_percentage = 75.0
        self.speed_state["effective_percentage"] = 25.0
        self.controller._mcp_call_sync = rpc
        self.controller._task = handle
        ok, message = self.controller.cancel(None)

        self.assertTrue(ok)
        self.assertIn("run-leftover", message)
        self.assertIn("Nav2 terminal: CANCELED", message)
        self.assertIn("session speed limit restored", message)
        self.assertIsNone(handle.active_nav_run_id)
        self.assertIsNone(handle.nav_speed_previous_percentage)
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)

    def test_cancel_leftover_recovery_failure_is_reported(self) -> None:
        calls = []
        self.controller.NAV_CANCEL_WAIT_S = 0.003
        self.controller.NAV_POLL_PERIOD_S = 0.001

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool in ("get_speed_limit", "set_speed_limit"):
                return self._speed_rpc(tool, args)
            if tool == "status":
                return {"state": "RUNNING"}
            if tool == "cancel":
                return {"accepted": True}
            return {}

        handle = self._handle()
        handle.state = "error"
        handle.active_nav_run_id = "run-stuck"
        handle.nav_speed_previous_percentage = 75.0
        self.speed_state["effective_percentage"] = 25.0
        self.controller._mcp_call_sync = rpc
        self.controller._task = handle
        ok, message = self.controller.cancel(None)

        self.assertFalse(ok)
        self.assertIn("run-stuck", message)
        self.assertIn("remained active or unconfirmed", message)
        self.assertEqual(handle.active_nav_run_id, "run-stuck")
        self.assertEqual(handle.nav_speed_previous_percentage, 75.0)
        self.assertEqual(self.speed_state["effective_percentage"], 25.0)
        self.assertFalse(any(tool == "set_speed_limit"
                             and args.get("percentage") == 75.0
                             for tool, args in calls))

    def test_cancel_of_a_finished_task_without_a_run_is_a_noop(self) -> None:
        calls = []
        self.controller._mcp_call_sync = (
            lambda tool, args, **_: calls.append((tool, args)) or {})
        handle = self._handle()
        handle.state = "done"
        self.controller._task = handle
        ok, message = self.controller.cancel(None)

        self.assertTrue(ok)
        self.assertIn("no-op", message)
        self.assertEqual(calls, [])

    def test_stop_runtime_cancels_a_leftover_nav_run(self) -> None:
        calls = []
        self.controller._mcp_call_sync = (
            lambda tool, args, **_: calls.append((tool, args)) or {})
        handle = self._handle()
        handle.state = "error"
        handle.active_nav_run_id = "run-shutdown"
        self.controller._task = handle
        budgets = []
        self.controller._mcp_call_sync = (
            lambda tool, args, timeout_s=None: calls.append((tool, args))
            or budgets.append(timeout_s) or {})
        self.controller.stop_runtime()

        self.assertIn(("cancel", {"run_id": "run-shutdown"}), calls)
        self.assertEqual(budgets, [self.controller.NAV_SHUTDOWN_CANCEL_S])

    def test_status_without_known_field_still_confirms_the_run(self) -> None:
        """`known` is explore's own status field; navigation providers
        need not send it, and a stateful answer must still count."""
        calls = []

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool == "navigate":
                return {"accepted": True, "run_id": "run-noknown"}
            if tool == "status":
                return {"state": "SUCCEEDED"}
            return self._speed_rpc(tool, args)

        self.controller._mcp_call_sync = rpc
        handle = self._handle()
        self.controller._prepare_nav_speed_limit(handle)
        ok, detail = self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle,
        )

        self.assertTrue(ok)
        self.assertIn("SUCCEEDED", detail)
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)

    def test_quantized_session_limit_within_one_point_is_accepted(self) -> None:
        calls = []

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool == "navigate":
                calls[-1] = (tool, self.speed_state["effective_linear_speed_mps"])
                return {"accepted": True, "run_id": "run-quantized"}
            if tool == "status":
                return {"state": "SUCCEEDED"}
            if tool == "set_speed_limit" and args["percentage"] == 25.0:
                # Of Nav2's 0.4 m/s maximum: one percentage point rounds
                # the requested 25% up to 26% = 0.104 m/s.
                self.speed_state["effective_percentage"] = 26.0
                self.speed_state["effective_linear_speed_mps"] = 0.104
                return {
                    "accepted": True,
                    "effective_percentage": 26.0,
                    "effective_linear_speed_mps": 0.104,
                    "scope": "session",
                }
            return self._speed_rpc(tool, args)

        self.controller._mcp_call_sync = rpc
        handle = self._handle()
        self.controller._prepare_nav_speed_limit(handle)
        ok, _ = self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle,
        )

        self.assertTrue(ok)
        navigate_index = next(i for i, call in enumerate(calls)
                              if call[0] == "navigate")
        self.assertLessEqual(calls[navigate_index][1], 0.104)
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)

    def test_cancel_rejection_of_a_pruned_run_counts_as_ended(self) -> None:
        calls = []
        status_count = 0

        def rpc(tool, args, **_):
            nonlocal status_count
            calls.append((tool, args))
            if tool in ("get_speed_limit", "set_speed_limit"):
                return self._speed_rpc(tool, args)
            if tool == "navigate":
                return {"accepted": True, "run_id": "run-pruned"}
            if tool == "status":
                status_count += 1
                return ({"state": "RUNNING"} if status_count == 1
                        else {"known": False})
            if tool == "cancel":
                return {"accepted": False, "detail": "no such run"}
            return {}

        self.controller._mcp_call_sync = rpc
        handle = self._handle()
        self.controller._prepare_nav_speed_limit(handle)
        ok, detail = self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=0.0, cancel_evt=handle,
        )

        self.assertFalse(ok)
        self.assertIn("UNTRACKED", detail)
        self.assertIn(("cancel", {"run_id": "run-pruned"}), calls)
        self.assertIsNone(handle.active_nav_run_id)
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)

    def test_restore_failure_reports_each_cause_once(self) -> None:
        calls = []

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool == "get_speed_limit":
                return self._speed_rpc(tool, args)
            if tool == "set_speed_limit":
                if args["percentage"] < 75.0:
                    return self._speed_rpc(tool, args)
                return {"accepted": False, "detail": "restore unavailable"}
            if tool == "navigate":
                return {"accepted": True, "run_id": "run-message"}
            if tool == "status":
                return {"known": True, "state": "SUCCEEDED"}
            return {}

        self.controller._mcp_call_sync = rpc
        self.controller._explore = lambda handle: self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle)
        handle = self._handle()
        self.controller._task = handle
        self.controller._run_task(handle)

        self.assertEqual(handle.state, "error")
        self.assertEqual(handle.detail.count("did not confirm restoration"), 1)
        self.assertEqual(handle.detail.count("restore unavailable"), 1)

    def test_pruned_run_ends_the_poll_immediately(self) -> None:
        """A provider that forgets a run the moment it ends cannot be
        polled to success — but the leg must not burn its whole timeout
        pretending the run might still be going."""
        calls = []

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool == "navigate":
                return {"accepted": True, "run_id": "run-pruned-ok"}
            if tool in ("get_speed_limit", "set_speed_limit"):
                return self._speed_rpc(tool, args)
            if tool == "status":
                return {"known": False}
            return {}

        self.controller._mcp_call_sync = rpc
        self.controller.NAV_POLL_PERIOD_S = 0.001
        handle = self._handle()
        self.controller._prepare_nav_speed_limit(handle)
        started = time.time()
        ok, detail = self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=5.0, cancel_evt=handle,
        )

        self.assertFalse(ok)   # success cannot be proven, so the leg fails
        self.assertIn("nav terminal: UNTRACKED", detail)
        self.assertLess(time.time() - started, 2.0)
        self.assertIsNone(handle.active_nav_run_id)
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)

    def test_accepted_cancel_of_a_pruned_run_does_not_burn_the_wait(self) -> None:
        calls = []
        status_count = 0

        def rpc(tool, args, **_):
            nonlocal status_count
            calls.append((tool, args))
            if tool == "navigate":
                return {"accepted": True, "run_id": "run-pruned-cancel"}
            if tool in ("get_speed_limit", "set_speed_limit"):
                return self._speed_rpc(tool, args)
            if tool == "status":
                status_count += 1
                return ({"state": "RUNNING"} if status_count == 1
                        else {"known": False})
            if tool == "cancel":
                return {"accepted": True}
            return {}

        self.controller._mcp_call_sync = rpc
        handle = self._handle()
        self.controller._prepare_nav_speed_limit(handle)
        started = time.time()
        ok, detail = self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=0.0, cancel_evt=handle,
        )

        self.assertFalse(ok)
        self.assertIn("UNTRACKED", detail)
        self.assertLess(time.time() - started, 2.0)   # NAV_CANCEL_WAIT_S is 10
        self.assertIsNone(handle.active_nav_run_id)
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)

    def test_restore_tolerates_one_quantization_point(self) -> None:
        """A prior session limit that sits off the provider's percentage
        grid restores to the neighbouring grid point, not to failure."""
        self.speed_state["effective_percentage"] = 37.5
        self.speed_state["effective_linear_speed_mps"] = 0.15
        calls = []

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool == "navigate":
                return {"accepted": True, "run_id": "run-restore-q"}
            if tool == "status":
                return {"state": "SUCCEEDED"}
            if tool == "set_speed_limit" and args["percentage"] == 25.0:
                self.speed_state["effective_percentage"] = 26.0
                self.speed_state["effective_linear_speed_mps"] = 0.104
                return {
                    "accepted": True,
                    "effective_percentage": 26.0,
                    "effective_linear_speed_mps": 0.104,
                    "scope": "session",
                }
            if tool == "set_speed_limit":
                # The provider quantizes the restore to 38% as well.
                self.speed_state["effective_percentage"] = 38.0
                self.speed_state["effective_linear_speed_mps"] = 0.152
                return {
                    "accepted": True,
                    "effective_percentage": 38.0,
                    "effective_linear_speed_mps": 0.152,
                    "scope": "session",
                }
            return self._speed_rpc(tool, args)

        self.controller._mcp_call_sync = rpc
        handle = self._handle()
        self.controller._prepare_nav_speed_limit(handle)
        ok, _ = self.controller._nav_navigate_blocking(
            1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle,
        )

        self.assertTrue(ok)
        self.assertIsNone(handle.nav_speed_previous_percentage)
        self.assertEqual(self.speed_state["effective_percentage"], 38.0)
        self.assertEqual(calls[-1][1]["percentage"], 37.5)

    def test_quantized_cap_overshoot_is_logged(self) -> None:
        """Accepting a rounded-up cap must not happen silently: for a
        small request the relative overshoot is real speed."""
        calls = []

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool == "navigate":
                calls[-1] = (tool, self.speed_state["effective_linear_speed_mps"])
                return {"accepted": True, "run_id": "run-quantized-log"}
            if tool == "status":
                return {"state": "SUCCEEDED"}
            if tool == "set_speed_limit" and args["percentage"] == 25.0:
                self.speed_state["effective_percentage"] = 26.0
                self.speed_state["effective_linear_speed_mps"] = 0.104
                return {
                    "accepted": True,
                    "effective_percentage": 26.0,
                    "effective_linear_speed_mps": 0.104,
                    "scope": "session",
                }
            return self._speed_rpc(tool, args)

        self.controller._mcp_call_sync = rpc
        handle = self._handle()
        self.controller._prepare_nav_speed_limit(handle)
        with self.assertLogs("explore_rbnx.controller", level="WARNING") as logs:
            ok, _ = self.controller._nav_navigate_blocking(
                1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle,
            )

        self.assertTrue(ok)
        self.assertTrue(any("quantized speed cap" in line
                            for line in logs.output))
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)

    def test_unreadable_prior_scope_fails_before_any_speed_change(self) -> None:
        self.speed_state["scope"] = "goal"
        handle = self._handle()
        with self.assertRaisesRegex(RuntimeError, "cannot safely save"):
            self.controller._prepare_nav_speed_limit(handle)
        self.assertFalse(any(event[0] == "set_speed_limit"
                             for event in self.speed_events))

    def test_task_reports_unreadable_speed_state_before_explore_starts(self) -> None:
        self.speed_state["scope"] = "goal"
        handle = self._handle()
        explored = []
        self.controller._explore = lambda h: explored.append(h)
        self.controller._run_task(handle)

        self.assertEqual(handle.state, "error")
        self.assertIn("cannot safely save the prior Nav2 session", handle.detail)
        self.assertEqual(explored, [])

    def test_missing_speed_limit_controls_fail_before_explore_starts(self) -> None:
        self.controller._nav_endpoints["get_speed_limit"] = None
        handle = self._handle()
        explored = []
        self.controller._explore = lambda h: explored.append(h)
        self.controller._run_task(handle)

        self.assertEqual(handle.state, "error")
        self.assertIn("speed-limit controls are unavailable", handle.detail)
        self.assertEqual(explored, [])

    def test_cap_below_nav_minimum_fails_before_any_speed_change(self) -> None:
        self.speed_state["min_percentage"] = 30.0
        handle = self._handle()  # 0.1 m/s is 25% of Nav2's 0.4 m/s maximum
        with self.assertRaisesRegex(RuntimeError, "below Nav2's minimum"):
            self.controller._prepare_nav_speed_limit(handle)
        self.assertFalse(any(event[0] == "set_speed_limit"
                             for event in self.speed_events))

    def test_speed_set_failure_restores_state_and_never_navigates(self) -> None:
        calls = []
        rejected_once = False

        def rpc(tool, args, **_):
            nonlocal rejected_once
            calls.append((tool, args))
            if tool == "navigate":
                return {"accepted": True, "run_id": "unexpected"}
            if tool == "set_speed_limit" and args["percentage"] == 25.0 \
                    and not rejected_once:
                rejected_once = True
                return {"accepted": False, "detail": "test rejection"}
            return self._speed_rpc(tool, args)

        self.controller._mcp_call_sync = rpc
        handle = self._handle()
        self.controller._prepare_nav_speed_limit(handle)
        with self.assertRaisesRegex(RuntimeError, "rejected"):
            self.controller._nav_navigate_blocking(
                1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle,
            )

        self.assertFalse(any(tool == "navigate" for tool, _ in calls))
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)

    def test_session_limit_that_would_exceed_cap_is_rejected_before_navigate(self) -> None:
        calls = []

        def rpc(tool, args, **_):
            calls.append((tool, args))
            if tool == "navigate":
                return {"accepted": True, "run_id": "unexpected"}
            if tool == "set_speed_limit" and args["percentage"] == 25.0:
                self.speed_state["effective_percentage"] = 30.0
                return {
                    "accepted": True,
                    "effective_percentage": 30.0,
                    "effective_linear_speed_mps": 0.12,
                    "scope": "session",
                }
            return self._speed_rpc(tool, args)

        self.controller._mcp_call_sync = rpc
        handle = self._handle()
        self.controller._prepare_nav_speed_limit(handle)
        with self.assertRaisesRegex(RuntimeError, "did not safely apply"):
            self.controller._nav_navigate_blocking(
                1.0, 2.0, yaw=None, timeout_s=1.0, cancel_evt=handle,
            )

        self.assertFalse(any(tool == "navigate" for tool, _ in calls))
        self.assertEqual(self.speed_state["effective_percentage"], 75.0)


if __name__ == "__main__":
    unittest.main()
