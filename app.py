"""Katomaran Visitor Counter - Optional Web Dashboard.

Provides an interactive local dashboard for running evaluations, monitoring
logs in real time, inspecting scorecards, and viewing visitor event timelines.
"""

import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

# Root directory of the visitor-counter project
ROOT_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Katomaran Visitor Counter",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)


def find_cli_python():
    """Locate the Python executable of the primary CLI virtual environment.

    Supports isolated dashboard environments by looking for the main project .venv,
    an explicit VCOUNT_CLI_PYTHON environment variable, or fallback to sys.executable.
    """
    env_override = os.environ.get("VCOUNT_CLI_PYTHON")
    if env_override and Path(env_override).exists():
        return Path(env_override)
    win_py = ROOT_DIR / ".venv" / "Scripts" / "python.exe"
    if win_py.exists():
        return win_py
    posix_py = ROOT_DIR / ".venv" / "bin" / "python"
    if posix_py.exists():
        return posix_py
    return Path(sys.executable)


def find_sample_videos():
    """Discover .mp4 videos inside the data/ folder."""
    data_dir = ROOT_DIR / "data"
    if not data_dir.exists():
        return []
    videos = sorted([p.relative_to(ROOT_DIR).as_posix() for p in data_dir.glob("*.mp4")])
    return videos


def find_baseline_files():
    """Discover baseline JSON files in the project root."""
    baselines = sorted([p.relative_to(ROOT_DIR).as_posix() for p in ROOT_DIR.glob("baseline*.json")])
    return baselines


def load_scorecard(out_dir: Path):
    """Load scorecard.json from output directory if available."""
    scorecard_path = out_dir / "scorecard.json"
    if scorecard_path.exists():
        try:
            return json.loads(scorecard_path.read_text(encoding="utf-8"))
        except Exception as e:
            st.error(f"Failed to read scorecard: {e}")
    return None


def load_events(out_dir: Path):
    """Load events.jsonl from output directory if available."""
    events_path = out_dir / "events.jsonl"
    events = []
    if events_path.exists():
        try:
            with open(events_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        events.append(json.loads(line))
        except Exception as e:
            st.error(f"Failed to read events.jsonl: {e}")
    return events


# ---------------- Sidebar ----------------
with st.sidebar:
    st.image(
        "https://raw.githubusercontent.com/tandpfun/skill-icons/main/icons/Python-Dark.svg",
        width=50,
    )
    st.title("Settings & Run")
    st.markdown("**CPU-Optimized Visitor Counter**")
    st.markdown("---")

    # Video Selection
    available_videos = find_sample_videos()
    video_options = available_videos + ["Custom path..."]
    default_video_idx = 0 if available_videos else 0

    selected_video_option = st.selectbox(
        "Select Video Source",
        options=video_options if video_options else ["None found"],
        index=default_video_idx,
    )

    if selected_video_option == "Custom path..." or not available_videos:
        video_source = st.text_input("Enter video file path or RTSP URL", value="")
    else:
        video_source = selected_video_option

    # Baseline Selection
    available_baselines = find_baseline_files()
    baseline_options = ["None (No baseline comparison)", "Auto-detect"] + available_baselines

    # Helper to auto-select matching baseline
    default_baseline_idx = 1 if available_baselines else 0
    selected_baseline_option = st.selectbox(
        "Comparison Baseline",
        options=baseline_options,
        index=default_baseline_idx,
    )

    if selected_baseline_option == "Auto-detect":
        if "183903" in video_source and "baseline.json" in available_baselines:
            resolved_baseline = "baseline.json"
        elif "190324" in video_source and "baseline_video2.json" in available_baselines:
            resolved_baseline = "baseline_video2.json"
        else:
            resolved_baseline = None
        if resolved_baseline:
            st.caption(f"Auto-selected: `{resolved_baseline}`")
        else:
            st.caption("No matching baseline detected; running without comparison.")
    elif selected_baseline_option == "None (No baseline comparison)":
        resolved_baseline = None
    else:
        resolved_baseline = selected_baseline_option

    # Configuration Path
    config_path = st.text_input("Config Path", value="config.json")

    # Output Directory Name
    st.markdown("---")
    timestamp_default = f"out_ui_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir_name = st.text_input(
        "Output Directory",
        value=st.session_state.get("current_out_dir", timestamp_default),
        help="Outputs will be saved in this directory. Must not be 'out' to protect baseline evidence.",
    )

    # Protection against overwriting baseline out/
    is_protected_out = out_dir_name.strip().rstrip("/\\").lower() == "out"
    if is_protected_out:
        st.error("⚠️ Overwriting the verified 'out/' baseline directory is disabled for safety.")

    # Check if target directory or system is locked by an active evaluation process
    global_lock_file = ROOT_DIR / ".eval_global.lock"
    target_dir_candidate = ROOT_DIR / out_dir_name
    dir_lock_file = target_dir_candidate / ".eval_running.lock"

    is_dir_locked = dir_lock_file.exists()
    is_global_locked = global_lock_file.exists()

    if is_dir_locked:
        st.warning(f"⚠️ `{out_dir_name}` is currently locked by an active evaluator.")
    elif is_global_locked and not st.session_state.get("is_running", False):
        st.warning("⚠️ An evaluation is already running on this system. Concurrent runs are blocked to protect CPU resources.")

    # Execution Button
    run_disabled = is_protected_out or is_dir_locked or (is_global_locked and not st.session_state.get("is_running", False)) or not video_source or st.session_state.get("is_running", False)

    start_button = st.button("🚀 Run Evaluation", type="primary", disabled=run_disabled, use_container_width=True)

    st.markdown("---")
    st.caption("Local Server Only • Privacy Preserved (No Biometric Crops Displayed)")


# ---------------- Main Layout ----------------
st.title("👥 Katomaran Visitor Counter")
st.markdown(
    """
    **High-throughput, lightweight unique visitor counting pipeline optimized for laptop CPU execution.**  
    Combines YOLOv8n-face detection, ArcFace (MobileFaceNet) feature embeddings, IoU multi-face tracking, 
    and SQLite ACID transactional persistence.
    """
)

tab_eval, tab_history, tab_arch = st.tabs(["📊 Evaluation & Results", "📈 Historical Benchmarks", "ℹ️ Architecture & Pipeline"])


# ---------------- Tab 1: Evaluation & Live Run ----------------
with tab_eval:
    # Execution Runner Logic
    if start_button:
        target_out = ROOT_DIR / out_dir_name
        dir_lock = target_out / ".eval_running.lock"
        global_lock = ROOT_DIR / ".eval_global.lock"

        if dir_lock.exists():
            st.error(f"⚠️ An evaluation is already actively running in `{out_dir_name}/`. Duplicate launch prevented.")
        elif global_lock.exists() and not st.session_state.get("is_running", False):
            st.error("⚠️ Another evaluation process is already actively running on this system. Duplicate launch prevented.")
        else:
            st.session_state["is_running"] = True
            st.session_state["current_out_dir"] = out_dir_name
            target_out.mkdir(parents=True, exist_ok=True)
            dir_lock.write_text(f"pid={os.getpid()};started={time.time()}", encoding="utf-8")
            global_lock.write_text(f"pid={os.getpid()};dir={out_dir_name};started={time.time()}", encoding="utf-8")

            cli_py = find_cli_python()
            st.info(f"Starting evaluation on `{video_source}` into `{out_dir_name}/` using `{cli_py.name}`...")

            # Construct CLI invocation using the official evaluator
            cmd = [
                str(cli_py),
                "eval.py",
                "--source",
                video_source,
                "--config",
                config_path,
                "--out",
                str(target_out),
            ]
            if resolved_baseline:
                cmd.extend(["--baseline", resolved_baseline])

            log_box = st.empty()
            log_lines = []
            start_time = time.time()

            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    cwd=str(ROOT_DIR),
                )

                # Stream output
                for line in iter(proc.stdout.readline, ""):
                    log_lines.append(line)
                    # Keep last 25 lines visible in live viewer
                    display_text = "".join(log_lines[-25:])
                    log_box.code(display_text, language="text")

                proc.stdout.close()
                return_code = proc.wait()
                elapsed_total = round(time.time() - start_time, 2)

                if return_code == 0:
                    st.success(f"✅ Evaluation completed successfully in {elapsed_total}s (Return Code: 0).")
                else:
                    st.error(f"❌ Evaluation finished with errors (Return Code: {return_code}). See logs below.")

            except Exception as exc:
                st.error(f"Execution failed: {exc}")
            finally:
                for lk in (dir_lock, global_lock):
                    if lk.exists():
                        try:
                            lk.unlink()
                        except Exception:
                            pass
                st.session_state["is_running"] = False

    # Display Results for the Selected or Current Output Directory
    active_out_dir = ROOT_DIR / st.session_state.get("current_out_dir", out_dir_name)

    if active_out_dir.exists():
        scorecard = load_scorecard(active_out_dir)
        events = load_events(active_out_dir)

        if scorecard:
            st.subheader("📋 Evaluation Scorecard")

            speed = scorecard.get("speed", {})
            latency = scorecard.get("latency_ms", {})
            cpu = scorecard.get("cpu", {})
            mem = scorecard.get("memory_mb", {})
            out_check = scorecard.get("output_check", {})
            baseline = scorecard.get("baseline", {})

            # Top KPI metrics
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                fps_val = speed.get("fps")
                st.metric("Throughput (FPS)", f"{fps_val:.2f}" if fps_val else "N/A")
            with col2:
                wall_val = speed.get("wall_s_end_to_end")
                st.metric("Wall Clock Time", f"{wall_val:.1f}s" if wall_val else "N/A")
            with col3:
                p50_val = latency.get("p50")
                st.metric("Latency p50", f"{p50_val:.1f} ms" if p50_val else "N/A")
            with col4:
                events_count = out_check.get("events", len(events))
                st.metric("Total Events", f"{events_count}")
            with col5:
                visitors_count = out_check.get("visitors", 0)
                st.metric("Unique Visitors", f"{visitors_count}")

            # Baseline Comparison and Output Integrity
            st.markdown("---")
            res_col1, res_col2 = st.columns(2)

            with res_col1:
                st.markdown("#### 🎯 Baseline Comparison")
                if baseline:
                    speedup = baseline.get("speedup")
                    matched = baseline.get("events_matching")
                    base_events = baseline.get("events_in_baseline")
                    now_events = baseline.get("events_now")

                    st.write(f"- **Speedup vs Baseline:** **{speedup}x**")
                    st.write(f"- **Baseline Events:** {base_events} | **Current Events:** {now_events}")
                    st.write(f"- **Matched Events (±0.25s):** **{matched} / {base_events}**")

                    if matched == base_events == now_events:
                        st.success("✅ **100% Match:** Event count and timing match baseline exactly.")
                    else:
                        st.warning(f"⚠️ Event count or timing differs ({matched}/{base_events} matched).")
                else:
                    st.info("No baseline comparison specified for this run.")

            with res_col2:
                st.markdown("#### 🛡️ Output Integrity Verification")
                passed = out_check.get("passed", False)
                problems = out_check.get("problems", [])
                if passed:
                    st.success("✅ **PASS:** Output check verified complete & consistent.")
                    st.caption("Every entry has an exit; crops, database rows, and event logs verified consistent.")
                else:
                    st.error(f"❌ **FAIL:** {len(problems)} integrity problem(s) detected.")
                    for prob in problems[:5]:
                        st.write(f"- {prob}")

            # System Resource Utilization
            with st.expander("💻 System Resource Utilization (CPU & Memory)"):
                mcol1, mcol2, mcol3, mcol4 = st.columns(4)
                with mcol1:
                    st.write(f"**CPU Time:** {cpu.get('cpu_s', 'N/A')} s")
                with mcol2:
                    st.write(f"**Average Cores Busy:** {cpu.get('avg_cores', 'N/A')}")
                with mcol3:
                    st.write(f"**Peak Memory (RSS):** {mem.get('peak', 'N/A')} MB")
                with mcol4:
                    growth = mem.get("growth")
                    st.write(f"**Memory Growth:** {growth:+.1f} MB" if growth is not None else "N/A")

            # Visitor Events Timeline Table
            st.markdown("---")
            st.subheader(f"👥 Visitor Event Timeline ({len(events)} events recorded)")
            st.caption("🔒 **Privacy Guarantee:** Facial crops and biometric embedding vectors are suppressed.")

            if events:
                df = pd.DataFrame(events)
                # Keep required non-biometric fields
                display_cols = [c for c in ["face_id", "event", "video_time_s", "bbox"] if c in df.columns]
                df_display = df[display_cols].copy()
                if "video_time_s" in df_display.columns:
                    df_display["video_time_s"] = df_display["video_time_s"].round(2)

                st.dataframe(
                    df_display,
                    use_container_width=True,
                    column_config={
                        "face_id": st.column_config.NumberColumn("Visitor Face ID", format="%d"),
                        "event": st.column_config.TextColumn("Event Type"),
                        "video_time_s": st.column_config.NumberColumn("Video Time (seconds)", format="%.2f s"),
                        "bbox": st.column_config.ListColumn("Bounding Box [x1, y1, x2, y2]"),
                    },
                    hide_index=True,
                )
            else:
                st.info("No events recorded in this output directory.")

        else:
            st.info(f"Directory `{out_dir_name}` exists but contains no scorecard yet. Click 'Run Evaluation' above.")
    else:
        st.info("Select a video and click **🚀 Run Evaluation** in the sidebar to view live results.")


# ---------------- Tab 2: Historical Benchmarks ----------------
with tab_history:
    st.subheader("📊 Submitted Offline Evaluation Benchmarks")
    st.markdown(
        """
        Reference benchmarks recorded on the test machine (Intel i5 CPU, 10 physical cores / 12 logical cores, 16 GB RAM)
        using the CPU-only execution provider.
        """
    )

    col_bench1, col_bench2 = st.columns(2)

    with col_bench1:
        st.markdown("### Video 1: `record_20250620_183903.mp4`")
        st.markdown("**1502 frames • 60.0s @ 25.03 FPS**")
        df_v1 = pd.DataFrame(
            {
                "Metric": [
                    "Throughput (Speed)",
                    "Wall Clock Time",
                    "CPU Seconds",
                    "Latency p50",
                    "Latency p95",
                    "Latency Max",
                    "Events Recorded",
                    "Unique Visitors",
                    "Baseline Match",
                ],
                "Baseline (Unmodified)": [
                    "2.53 FPS",
                    "595.53 s (~9m 55s)",
                    "5022.3 s",
                    "18,511.4 ms",
                    "28,979.0 ms",
                    "31,001.6 ms",
                    "12 (6 in, 6 out)",
                    "6 visitors",
                    "—",
                ],
                "Optimized (Final)": [
                    "6.80 FPS",
                    "222.38 s (~3m 42s)",
                    "2138.5 s",
                    "6,380.3 ms",
                    "14,071.4 ms",
                    "18,990.3 ms",
                    "12 (6 in, 6 out)",
                    "6 visitors",
                    "12 / 12 (100%)",
                ],
                "Improvement": [
                    "+168.8% (2.69x speedup)",
                    "-373.15 s (62.7% faster)",
                    "-2883.8 s (-57.4% CPU load)",
                    "-65.5% latency reduction",
                    "-51.4% latency reduction",
                    "-38.7% latency reduction",
                    "Exact match",
                    "Exact match",
                    "100% Correctness Match",
                ],
            }
        )
        st.dataframe(df_v1, hide_index=True, use_container_width=True)

    with col_bench2:
        st.markdown("### Video 2: `record_20250620_190324.mp4`")
        st.markdown("**850 frames • 34.0s @ 25.00 FPS**")
        df_v2 = pd.DataFrame(
            {
                "Metric": [
                    "Throughput (Speed)",
                    "Wall Clock Time",
                    "CPU Seconds",
                    "Latency p50",
                    "Latency p95",
                    "Latency Max",
                    "Events Recorded",
                    "Unique Visitors",
                    "Baseline Match",
                ],
                "Baseline (Unmodified)": [
                    "1.76 FPS",
                    "482.41 s (~8m 02s)",
                    "4163.5 s",
                    "28,111.9 ms",
                    "32,971.8 ms",
                    "33,969.8 ms",
                    "6 (3 in, 3 out)",
                    "3 visitors",
                    "—",
                ],
                "Optimized (Final)": [
                    "4.93 FPS",
                    "172.48 s (~2m 52s)",
                    "1669.9 s",
                    "12,028.9 ms",
                    "19,252.3 ms",
                    "21,980.2 ms",
                    "6 (3 in, 3 out)",
                    "3 visitors",
                    "6 / 6 (100%)",
                ],
                "Improvement": [
                    "+180.1% (2.80x speedup)",
                    "-309.93 s (64.2% faster)",
                    "-2493.6 s (-59.9% CPU load)",
                    "-57.2% latency reduction",
                    "-41.6% latency reduction",
                    "-35.3% latency reduction",
                    "Exact match",
                    "Exact match",
                    "100% Correctness Match",
                ],
            }
        )
        st.dataframe(df_v2, hide_index=True, use_container_width=True)


# ---------------- Tab 3: Architecture & Pipeline ----------------
with tab_arch:
    st.subheader("🏗️ System Architecture & Optimization Strategy")
    st.markdown(
        """
        The visitor counter uses a modular 5-stage CPU pipeline designed for real-time edge execution:
        
        1. **Source Reader (`vcount/source.py`)**:
           - Threaded video capture with queue buffering.
           - Adaptive reconnection logic for live RTSP streams.
        
        2. **Face Detection & Tracking (`vcount/pipeline.py` & `vcount/tracker.py`)**:
           - Standard YOLOv8n-face ONNX model on CPU.
           - Dynamic frame skipping with IoU (Intersection-over-Union) multi-face spatial tracking between detection cycles.
           - Region-of-Interest (RoI) crop extraction preserving exact coordinates.
        
        3. **Biometric Re-Identification (`vcount/recognition.py`)**:
           - MobileFaceNet ArcFace embedding generation on high-quality face crops.
           - Vectorized cosine distance matching against the known visitor gallery.
           - Multi-template gallery per identity with anchor embedding protection.
        
        4. **Visit Lifecycle Manager (`vcount/visits.py`)**:
           - State machine tracking entry and exit thresholds.
           - Debounce grace period to prevent duplicate bounce events.
        
        5. **Persistent Store (`vcount/store.py`)**:
           - ACID SQLite transactional storage with Write-Ahead Logging (WAL).
           - Atomically synchronized writes across `events.jsonl`, `events.log`, `visitors.db`, and face crops.
           - Two-phase crash recovery and reconciliation to guarantee zero orphaned records or files.
        """
    )
