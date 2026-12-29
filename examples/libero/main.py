# ruff: noqa: UP007, UP045
# The LIBERO simulator environment uses Python 3.8.
import collections
import contextlib
import dataclasses
import hashlib
import logging
import math
import pathlib
import sys
from typing import Optional

import imageio
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from examples.libero import eval_state
from examples.libero import retrieval_trace

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


@dataclasses.dataclass
class Args:
    #################################################################################################################
    # Model server parameters
    #################################################################################################################
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_spatial"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    )
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 20  # Number of rollouts per task
    task_ids: Optional[str] = None

    #################################################################################################################
    # Utils
    #################################################################################################################
    video_out_path: str = "data/libero/videos"  # Path to save videos

    seed: int = 7  # Random Seed (for reproducibility)
    results_path: Optional[str] = None  # Default: <video_out_path>/results.json
    resume: bool = False
    policy_id: Optional[str] = None  # Required for resume if the server does not identify its checkpoint.
    import_legacy_log: Optional[str] = None  # Explicitly adopt completed episodes from one old eval log.
    import_only: bool = False  # Validate/publish the legacy ledger without starting rollouts.

    retrieval_trace_dir: Optional[str] = None  # Record online retrieval diagnostics when supplied.

    def __post_init__(self):
        if min(self.resize_size, self.replan_steps, self.num_trials_per_task) < 1 or self.num_steps_wait < 0:
            raise ValueError("Invalid image/replan/trial/warmup settings")
        if self.import_legacy_log and self.resume:
            raise ValueError("Use --args.import-legacy-log once, then --args.resume on subsequent invocations")
        if self.import_only and not self.import_legacy_log:
            raise ValueError("--args.import-only requires --args.import-legacy-log")


def _get_suite(name):
    from libero.libero import benchmark

    return benchmark.get_benchmark_dict()[name]()


def _task_path(task):
    from libero.libero import get_libero_path

    return pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file


def _plan(args, suite):
    maximum = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
    if args.task_suite_name not in maximum:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")
    task_ids = [int(x) for x in args.task_ids.split(",")] if args.task_ids else list(range(suite.n_tasks))
    if not task_ids or len(set(task_ids)) != len(task_ids) or any(t < 0 or t >= suite.n_tasks for t in task_ids):
        raise ValueError("Task IDs must be distinct valid suite indices")
    plan = []
    for task_id in task_ids:
        task = suite.get_task(task_id)
        states = suite.get_task_init_states(task_id)
        if args.num_trials_per_task > len(states):
            raise ValueError("Requested more trials than available LIBERO initial states")
        selected = np.ascontiguousarray(np.asarray(states[: args.num_trials_per_task]))
        signature = {
            "task_id": task_id,
            "description": str(task.language),
            "bddl_sha256": eval_state.file_digest(_task_path(task)),
            "initial_states_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
            "initial_states_shape": list(selected.shape),
            "initial_states_dtype": str(selected.dtype),
        }
        plan.append((task_id, task, states, signature))
    return maximum[args.task_suite_name], task_ids, plan


def _rollout(args, env, initial_state, description, client, max_steps, trace=None):
    env.reset()
    obs = env.set_init_state(initial_state)
    action_plan = collections.deque()
    images = []
    control_steps = 0
    success = False
    chunk_index = 0
    for step in range(max_steps + args.num_steps_wait):
        if step < args.num_steps_wait:
            obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
            continue
        # Dataset and policy inputs share this 180-degree camera rotation.
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, args.resize_size, args.resize_size))
        wrist_img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
        )
        # The rollout video shows external (left) and wrist (right); policy
        # observations remain separate camera images.
        images.append(np.concatenate((img, wrist_img), axis=1))
        if not action_plan:
            request = {
                "observation/image": img,
                "observation/wrist_image": wrist_img,
                "observation/state": np.concatenate(
                    (
                        obs["robot0_eef_pos"],
                        _quat2axisangle(obs["robot0_eef_quat"]),
                        obs["robot0_gripper_qpos"],
                    )
                ),
                "prompt": description,
            }
            response = client.infer(request)
            chunk = np.asarray(response["actions"])
            if chunk.ndim != 2 or chunk.shape[1] != 7 or len(chunk) < args.replan_steps or not np.isfinite(chunk).all():
                raise ValueError("Policy must return finite [horizon,7] actions with horizon >= replan_steps")
            if trace is not None:
                trace.query(request, response, control_step=control_steps, simulator_step=step)
            action_plan.extend(chunk[: args.replan_steps])
            chunk_index = 0
        action = action_plan.popleft()
        obs, _, done, _ = env.step(action.tolist())
        if trace is not None:
            trace.executed(action, simulator_step=step, chunk_index=chunk_index)
        chunk_index += 1
        control_steps += 1
        if done:
            success = True
            break
    return success, control_steps, images


def _write_video(args, run_id, task_id, trial_id, success, images):
    directory = pathlib.Path(args.video_out_path) / f"task_{task_id:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run_id}--task={task_id:03d}--trial={trial_id:03d}--success={success}.mp4"
    temporary = path.with_name(path.stem + ".partial.mp4")
    try:
        imageio.mimwrite(temporary, [np.asarray(image) for image in images], fps=10)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return str(path.resolve())


def _print_summary(results):
    summary = results.state["summary"]
    logging.info("================ TASK-WISE RESULTS ================")
    for task_id, values in summary["per_task"].items():
        logging.info(
            "Task %s: %d/%d successful (%s)",
            task_id,
            values["successes"],
            values["completed"],
            "{:.3f}".format(values["success_rate"]) if values["success_rate"] is not None else "pending",
        )
    logging.info(
        "Total episodes: %d/%d; successes: %d; overall success rate: %s",
        summary["completed"],
        summary["planned"],
        summary["successes"],
        summary["success_rate"],
    )


def eval_libero(args: Args) -> None:
    np.random.seed(args.seed)
    suite = _get_suite(args.task_suite_name)
    max_steps, task_ids, plan = _plan(args, suite)
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    server_metadata = client.get_server_metadata()
    if args.retrieval_trace_dir:
        retrieval_trace.capability(server_metadata)
    contract = {
        "protocol": "libero_episode_boundary_v1",
        "task_suite_name": args.task_suite_name,
        "task_ids": task_ids,
        "num_trials_per_task": args.num_trials_per_task,
        "resize_size": args.resize_size,
        "replan_steps": args.replan_steps,
        "num_steps_wait": args.num_steps_wait,
        "seed": args.seed,
        "max_steps": max_steps,
        "render_resolution": LIBERO_ENV_RESOLUTION,
        "tasks": [signature for _, _, _, signature in plan],
        "policy": eval_state.policy_identity(
            server_metadata, args.policy_id, require=bool(args.resume or args.import_legacy_log)
        ),
    }
    if not args.policy_id and not any(
        key in contract["policy"]["server_metadata"] for key in ("checkpoint_path", "checkpoint_sha256", "model_id")
    ):
        logging.info("Server has no checkpoint ID; set --args.policy-id on the first invocation to enable resume")
    results_path = (
        pathlib.Path(args.results_path) if args.results_path else pathlib.Path(args.video_out_path) / "results.json"
    )
    with eval_state.EvalResults(results_path, contract, resume=args.resume) as results:
        if args.import_legacy_log:
            records, provenance = eval_state.import_legacy(args.import_legacy_log, args.video_out_path, contract)
            results.import_records(records, provenance)
            logging.info(
                "Imported %d old episode records. Original logs did not fingerprint policy/config; "
                "the explicit import binds them to the supplied current contract.",
                len(records),
            )
        else:
            results.initialize()
        logging.info("Task suite: %s", args.task_suite_name)
        logging.info("Evaluation results: %s", results_path)
        logging.info("Evaluating on tasks: %s", task_ids)
        _print_summary(results)
        if args.import_only:
            return
        trace_context = (
            retrieval_trace.TraceRun(args.retrieval_trace_dir, results.state["run_id"], contract, server_metadata)
            if args.retrieval_trace_dir
            else contextlib.nullcontext(None)
        )
        with trace_context as traces:
            if traces is not None:
                for record in results.state["episodes"]:
                    if record["status"] == "completed" and record.get("retrieval_trace"):
                        retrieval_trace.validate_reference(
                            record["retrieval_trace"],
                            run_id=results.state["run_id"],
                            task_id=record["task_id"],
                            trial_id=record["trial_id"],
                            success=record["success"],
                        )
            _evaluate_pending(args, plan, results, client, max_steps, traces)


def _evaluate_pending(args, plan, results, client, max_steps, traces):
    for task_id, task, states, _ in tqdm.tqdm(plan):
        pending = [trial for trial in range(args.num_trials_per_task) if not results.completed(task_id, trial)]
        if not pending:
            logging.info("Skipping completed task %d", task_id)
            continue
        env, description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
        try:
            for trial in tqdm.tqdm(pending):
                logging.info("Task %d / trial %d: %s", task_id, trial, description)
                trace = traces.episode(task_id, trial, str(description)) if traces is not None else None
                try:
                    success, steps, images = _rollout(
                        args, env, states[trial], str(description), client, max_steps, trace
                    )
                    video = _write_video(args, results.state["run_id"], task_id, trial, success, images)
                    reference = trace.finish(status="completed", success=bool(success)) if trace is not None else None
                    results.record(
                        {
                            "task_id": task_id,
                            "trial_id": trial,
                            "initial_state_id": trial,
                            "status": "completed",
                            "success": bool(success),
                            "control_steps": steps,
                            "video_path": video,
                            "video_layout": "external_left_wrist_right",
                            "source": "eval",
                            **({"retrieval_trace": reference} if reference is not None else {}),
                        }
                    )
                except BaseException as error:
                    reference = None
                    if trace is not None:
                        try:
                            reference = trace.finish(status="interrupted", error=f"{type(error).__name__}: {error}")
                        except Exception:
                            logging.exception("Could not save the interrupted retrieval trace")
                    results.record(
                        {
                            "task_id": task_id,
                            "trial_id": trial,
                            "initial_state_id": trial,
                            "status": "error",
                            "error": f"{type(error).__name__}: {error}",
                            "source": "eval",
                            **({"retrieval_trace": reference} if reference is not None else {}),
                        }
                    )
                    logging.exception("Episode interrupted; resume will retry task %d / trial %d", task_id, trial)
                    raise
                summary = results.state["summary"]
                logging.info("Success: %s", success)
                logging.info("# episodes completed so far: %d", summary["completed"])
                logging.info("# successes: %d (%.1f%%)", summary["successes"], summary["success_rate"] * 100)
        finally:
            env.close()
        _print_summary(results)
    _print_summary(results)


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    from libero.libero.envs import OffScreenRenderEnv

    task_description = task.language
    task_bddl_file = _task_path(task)
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)
