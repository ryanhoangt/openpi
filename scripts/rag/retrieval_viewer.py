"""CPU retrieval explorer for dataset observations and recomputed rollouts."""

import argparse
from pathlib import Path
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.rag import retrieval_viewer_data as data


@st.cache_data(max_entries=8, show_spinner=False)
def load_run(path, token):
    return data.read_run(path)


@st.cache_data(max_entries=2, show_spinner="Opening query and demonstration snapshots…")
def load_episode(path, token, digest, fingerprint):
    return data.read_episode(path, digest, fingerprint)


def move_query(delta, count):
    st.session_state.query = min(max(st.session_state.query + delta, 0), count - 1)


def pick_query(index):
    st.session_state.query = int(index)


def timeline(episode, query):
    trace = pd.DataFrame(data.score_trace(episode))
    columns = [name for name in ("top1_score", "top2_score") if name in trace]
    long = trace.melt(id_vars=["frame", "top1_memory"], value_vars=columns, var_name="rank", value_name="score")
    lines = (
        alt.Chart(long)
        .mark_line(point=True)
        .encode(
            x=alt.X("frame:Q", title="Video frame" if "rollout" in episode["metadata"] else "Dataset frame"),
            y=alt.Y("score:Q", scale=alt.Scale(zero=False), title="Cosine similarity"),
            color="rank:N",
            tooltip=["frame:Q", "rank:N", alt.Tooltip("score:Q", format=".5f"), "top1_memory:Q"],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"frame": [int(episode["frame_indices"][query])]}))
        .mark_rule(color="#e06030")
        .encode(x="frame:Q")
    )
    st.altair_chart((lines + rule).properties(height=210), use_container_width=True)
    with st.expander("Top-1 source and score gap over time"):
        trace["source"] = [
            data.source_label(episode["metadata"]["candidate_sources"][data.candidate_row(episode, index)])
            for index in trace["top1_memory"]
        ]
        st.dataframe(trace, hide_index=True, use_container_width=True)
        if "score_gap" in trace:
            for index in trace["score_gap"].nsmallest(3).index:
                st.button(
                    f"Jump to frame {int(trace.loc[index, 'frame'])} · gap {trace.loc[index, 'score_gap']:.5f}",
                    on_click=pick_query,
                    args=(index,),
                    key=f"jump_{index}",
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", default="data/rag/retrieval_cache")
    args = parser.parse_args()
    st.set_page_config(page_title="RA-pi05 retrieval explorer", page_icon="🔎", layout="wide")
    st.title("RA-pi05 retrieval explorer")
    st.caption("Compare dataset or rollout observations with demonstrations ranked by the fixed retriever.")
    with st.sidebar:
        st.header("Query selection")
        root = st.text_input("Cache directory", args.cache_root)
        if st.button("Refresh caches"):
            load_run.clear()
            load_episode.clear()
        directories = data.discover_runs(root)
        if not directories:
            st.info("No dataset-retrieval caches or rollout caches found. Run a retrieval precompute script first.")
            st.stop()
        directory = st.selectbox("Cache / partition", directories, format_func=lambda value: Path(value).name)
        run = load_run(directory, data.file_token(Path(directory) / "manifest.json"))
        entries = run["entries"]
        rollout = run["manifest"]["kind"] == data.ROLLOUT_KIND
        if rollout:
            outcome = st.radio("Outcome", ["All", "Success", "Failure"], horizontal=True)
            if outcome != "All":
                entries = [e for e in entries if e["rollout"]["success"] == (outcome == "Success")]
        if not entries:
            st.info(
                "No cached trials match this outcome."
                if rollout and outcome != "All"
                else "No completed episode snapshots yet. Refresh after precompute publishes one."
            )
            st.stop()
        tasks = {data.task_key(e): e["prompt"] for e in entries}
        task = st.selectbox("Task", sorted(tasks), format_func=lambda t: f"{t[0]} · {t[1]}: {tasks[t]}")
        selected = [e for e in entries if data.task_key(e) == task]
        by_episode = {data.episode_id(entry): entry for entry in selected}
        episode_id = st.selectbox("Trial" if rollout else "Episode", list(by_episode))
        entry = by_episode[episode_id]
        camera = st.radio("Camera", ["Both", "External", "Wrist"], horizontal=True)
        st.caption(f"{len(entries)} cached episodes · {run['manifest']['status']}")
    episode = load_episode(
        entry["path"], data.file_token(entry["path"]), entry["sha256"], run["manifest"]["fingerprint"]
    )
    metadata = episode["metadata"]
    context = (entry["path"], entry["sha256"])
    if st.session_state.get("episode_context") != context:
        st.session_state.episode_context = context
        st.session_state.query = 0
    count, available_k = episode["topk_scores"].shape
    st.session_state.query = min(st.session_state.query, count - 1)
    with st.sidebar:
        display_k = st.number_input(
            "Retrieved candidates shown",
            min_value=1,
            max_value=available_k,
            value=min(6, available_k),
            key=f"display_k_{available_k}",
        )
    st.subheader(metadata["prompt"])
    if rollout:
        memory_task = metadata["retrieval_task"]
        status = "success" if metadata["rollout"]["success"] else "failure"
        st.caption(
            f"{task[0]} · benchmark task {task[1]} · trial {episode_id} · {status} · "
            f"memory {memory_task['dataset_id']} / task {memory_task['task_id']}"
        )
        st.info(
            f"Retrieval recomputed from compressed MP4 · diagnostic top-{available_k}. "
            "These rankings may differ from the original evaluation. "
            "Generated and executed policy actions are unavailable in this cache."
        )
    else:
        st.caption(f"{metadata['partition']} · episode {episode_id} · complete query episode excluded from candidates")
        st.info(
            f"Offline dataset retrieval · diagnostic top-{available_k}. Policy K is unchanged. "
            "The score gap is cosine top-1 minus top-2, separate from the adherence loss."
        )
    navigation = st.columns([1, 7, 1])
    navigation[0].button(
        "← Previous",
        on_click=move_query,
        args=(-1, count),
        disabled=st.session_state.query == 0,
        use_container_width=True,
    )
    with navigation[1]:
        if count > 1:
            st.slider("Retrieval query (zero-based)", 0, count - 1, key="query")
        else:
            st.caption("One cached query")
    navigation[2].button(
        "Next →",
        on_click=move_query,
        args=(1, count),
        disabled=st.session_state.query == count - 1,
        use_container_width=True,
    )
    query = st.session_state.query
    frame = int(episode["frame_indices"][query])
    scores, indices = episode["topk_scores"][query], episode["topk_indices"][query]
    metrics = st.columns(4)
    metrics[0].metric("Query", f"{query + 1} / {count}")
    metrics[1].metric("Video frame" if rollout else "Dataset frame", frame)
    metrics[2].metric("Top-1 similarity", f"{scores[0]:.5f}")
    metrics[3].metric("Top-1 - top-2", f"{scores[0] - scores[1]:.5f}" if available_k > 1 else "N/A")
    left, right = st.columns(2)
    with left:
        st.subheader("Query observation")
        st.image(
            data.paired_views(episode["query_images"][query], camera),
            caption=f"{'Trial' if rollout else 'Episode'} {episode_id} · frame {frame} · {camera.lower()}",
            use_container_width=True,
        )
    with right:
        st.subheader("Retrieval across the episode")
        timeline(episode, query)
    if rollout:
        st.caption(f"Video frame {frame} · simulator step {int(episode['simulator_steps'][query])}")
        if st.checkbox("Show rollout video"):
            fps = metadata.get("video_fps")
            st.video(metadata["video_path"], start_time=int(frame / fps) if fps else 0)
    st.subheader("Ranked demonstrations")
    st.caption("Each card shows the source observation. The action chunk starts at that source frame.")
    for start in range(0, int(display_k), 3):
        for column, rank in zip(st.columns(3), range(start, min(start + 3, int(display_k))), strict=False):
            row = data.candidate_row(episode, indices[rank])
            with column:
                st.markdown(f"**#{rank + 1} · cosine {scores[rank]:.5f} · memory {indices[rank]}**")
                st.image(data.paired_views(episode["candidate_images"][row], camera), use_container_width=True)
                st.caption(data.source_label(metadata["candidate_sources"][row]))
    with st.expander("Inspect retrieved actions and ranking table"):
        rank = st.selectbox("Candidate rank", list(range(available_k)), format_func=lambda i: f"#{i + 1}")
        row = data.candidate_row(episode, indices[rank])
        values = np.where(episode["candidate_action_mask"][row], episode["candidate_actions"][row], np.nan)
        action_frame = pd.DataFrame(values[:, :7], columns=data.ACTION_NAMES).rename_axis("chunk step")
        st.caption(
            "Train-only normalized demonstration actions; padded timesteps are hidden. These are not policy predictions."
        )
        st.line_chart(action_frame, use_container_width=True)
        if not rollout and st.checkbox("Compare with query ground-truth actions"):
            target = np.where(episode["query_action_mask"][query], episode["query_actions"][query], np.nan)
            dimension = st.selectbox("Action dimension", list(range(7)), format_func=lambda i: data.ACTION_NAMES[i])
            st.line_chart(pd.DataFrame({"retrieved": values[:, dimension], "query target": target[:, dimension]}))
        st.dataframe(action_frame, use_container_width=True)
        st.download_button("Download candidate actions CSV", action_frame.to_csv(), "demo_actions.csv", "text/csv")
        st.dataframe(
            pd.DataFrame(
                {
                    "rank": np.arange(1, available_k + 1),
                    "memory_index": indices,
                    "similarity": scores,
                    "source": [
                        data.source_label(metadata["candidate_sources"][data.candidate_row(episode, i)])
                        for i in indices
                    ],
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
    with st.expander("Cache provenance"):
        st.json(metadata, expanded=False)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        st.error(str(error))
        st.caption("Check the cache directory or regenerate the affected cache.")
