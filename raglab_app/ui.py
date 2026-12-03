"""Streamlit pages backed exclusively by local API results."""

import os

import httpx
import plotly.graph_objects as go
import streamlit as st


def request(method, path, payload=None, params=None, *, raw=False, display=True):
    base = os.getenv("RAGLAB_API_URL", "http://127.0.0.1:8000").rstrip("/")
    try:
        with httpx.Client(base_url=base, timeout=190, trust_env=False) as client:
            response = client.request(method, path, json=payload, params=params)
            response.raise_for_status()
            return response.content if raw else response.json()
    except (httpx.HTTPError, ValueError) as exc:
        if display:
            message = "The local API is unavailable. Check service readiness."
            if isinstance(exc, httpx.HTTPStatusError):
                try:
                    detail = exc.response.json().get("detail")
                    if isinstance(detail, str):
                        message = detail
                    elif isinstance(detail, list):
                        message = (
                            "Some settings are invalid. Check the selected values."
                        )
                except ValueError:
                    pass
            st.warning(message)
        return None


def get(path, **kwargs):
    return request("GET", path, **kwargs)


def heading(title, description):
    st.title(title)
    st.caption(description)


def metric(value, suffix=""):
    return (
        f"{value:,.2f}{suffix}"
        if isinstance(value, float)
        else f"{value:,}{suffix}"
        if isinstance(value, int)
        else "N/A"
    )


def names(items, *, available=False):
    return {
        item["id"]: item["label"]
        for item in items
        if not available or item.get("available") is not False
    }


def choose(label, options, key, default=None):
    keys = list(options)
    return st.selectbox(
        label,
        keys,
        index=keys.index(default) if default in keys else 0,
        format_func=lambda key: options[key],
        key=key,
    )


def chart(figure, key=None, height=285):
    figure.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="#131d2c",
        plot_bgcolor="#131d2c",
        margin={"l": 22, "r": 22, "t": 30, "b": 25},
        font={"color": "#e7eef9", "family": "system-ui", "size": 13},
        legend={"orientation": "h"},
    )
    st.plotly_chart(figure, width="stretch", key=key, config={"displaylogo": False})


def rows_table(rows, *, empty="No records available.", **kwargs):
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch", **kwargs)
    else:
        st.info(empty)


def settings_form(registry, prefix, *, architecture=True):
    columns = st.columns(3)
    with columns[0]:
        architecture_id = (
            choose(
                "Architecture",
                names(registry["architectures"], available=True),
                f"{prefix}_arch",
                "dense",
            )
            if architecture
            else "dense"
        )
        embedding = choose(
            "Embedding model",
            names(registry["embeddings"], available=True),
            f"{prefix}_emb",
            "nomic",
        )
    with columns[1]:
        generation = choose(
            "Generation model",
            names(registry["generators"], available=True),
            f"{prefix}_gen",
            "qwen",
        )
        chunking = st.selectbox("Chunking", registry["chunking"], key=f"{prefix}_chunk")
    with columns[2]:
        top_k = st.slider("Top-k", 1, 6, 3, key=f"{prefix}_top")
        candidates = st.slider("Candidate pool", 6, 32, 12, key=f"{prefix}_candidate")
    with st.expander("Chunk and execution limits"):
        left, middle, right = st.columns(3)
        size = left.number_input(
            "Chunk characters", 128, 1800, 1000, key=f"{prefix}_size"
        )
        overlap = middle.number_input(
            "Overlap characters",
            0,
            min(500, size - 1),
            min(200, size - 1),
            key=f"{prefix}_overlap",
        )
        timeout = right.number_input(
            "Timeout seconds", 2, 90, 60, key=f"{prefix}_timeout"
        )
    return {
        "architecture": architecture_id,
        "embedding": embedding,
        "generation": generation,
        "chunking": chunking,
        "size": size,
        "overlap": overlap,
        "top_k": top_k,
        "candidates": candidates,
        "timeout_seconds": timeout,
    }


def result_view(result, prefix):
    st.markdown("#### Answer")
    st.text(result["answer"])
    trace = result["execution"]
    columns = st.columns(3)
    columns[0].metric("Query latency", metric(result["timings"].get("total_ms"), " ms"))
    columns[1].metric("LLM calls", metric(trace.get("llm_calls")))
    columns[2].metric(
        "Output tokens",
        metric(
            trace.get("output_tokens") if trace.get("token_usage_complete") else None
        ),
    )
    items = result["evidence"]
    cited = [row for row in items if row["cited"]]
    st.markdown("#### Citations")
    if cited:
        for item in cited:
            provenance = item["provenance"]
            cols = st.columns([3, 1])
            cols[0].text(f"[{item['rank']}] {provenance['title']}")
            if provenance.get("url"):
                cols[1].link_button("Source", provenance["url"])
    else:
        st.info("This response contains no cited passage.")
    st.markdown("#### Retrieved evidence")
    for item in items:
        provenance = item["provenance"]
        badge = " · Cited" if item["cited"] else ""
        with st.expander(
            f"[{item['rank']}] {provenance['title']} · {metric(item['score'])}{badge}"
        ):
            st.text(item["text"])
            st.caption(
                f"Character offsets {provenance.get('start')}–{provenance.get('end')}"
                + (
                    f" · Parent {provenance['parent_start']}–{provenance['parent_end']}"
                    if provenance.get("parent_start") is not None
                    else ""
                )
            )
            st.code(item["id"], language=None)
    with st.expander("Execution trace and model revisions"):
        st.json(
            {
                "fingerprint": result["fingerprint"],
                "models": result["models"],
                "execution": trace,
            },
            expanded=False,
        )


def overview():
    heading(
        "Overview",
        "Local retrieval experiments, evaluation coverage, and service readiness.",
    )
    registry, catalog, status = get("/v1/registry"), get("/v1/catalog"), get("/ready")
    runs = get("/v1/runs", display=False) or []
    if registry and catalog:
        architectures = registry["architectures"]
        models = registry["embeddings"] + registry["generators"]
        columns = st.columns(4)
        columns[0].metric("Architectures", len(architectures))
        columns[1].metric(
            "Available models", sum(item.get("available") is True for item in models)
        )
        columns[2].metric(
            "GeoAI retrieval docs",
            metric(
                next(
                    (
                        row.get("documents")
                        for row in catalog["corpora"]
                        if row["id"] == "geoai"
                    ),
                    None,
                )
            ),
        )
        columns[3].metric(
            "Prepared cases",
            sum(
                sum(item["counts"].values())
                for item in catalog["datasets"]
                if item["id"] != "challenge"
            ),
        )
    if status:
        st.caption(
            f"API online  ·  Ollama {'online' if status['ollama'] else 'unavailable'}  ·  MLflow {'online' if status['mlflow'] else 'unavailable'}"
        )
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Recent experiments")
        rows_table(
            [
                {
                    "Run": run["id"],
                    "Scope": run["kind"],
                    "Completed": run["completed"],
                    "Configurations": run["experiments"],
                }
                for run in runs[:6]
            ],
            empty="Completed development runs will appear here.",
        )
    with right:
        st.subheader("Measured retrieval")
        plotted = False
        for run in runs[:4]:
            data = get(f"/v1/runs/{run['id']}/evaluation", display=False)
            if not data:
                continue
            values = [
                row
                for row in data["aggregates"]
                if row["metric"] == "evidence_group_recall_at_k"
                and row.get("mean") is not None
            ]
            if values:
                chart(
                    go.Figure(
                        go.Bar(
                            x=[row["mean"] for row in values[:8]],
                            y=[row["experiment"] for row in values[:8]],
                            orientation="h",
                            marker_color="#55dac6",
                        )
                    ).update_xaxes(range=[0, 1], title_text="Evidence-group recall")
                )
                st.caption(f"{run['kind'].title()} · {run['id']}")
                plotted = True
                break
        if not plotted:
            st.info(
                "A stored comparison with evidence annotations will populate this chart."
            )


def playground():
    heading(
        "RAG Playground", "Ask one question and inspect the passages behind its answer."
    )
    registry, catalog = get("/v1/registry"), get("/v1/catalog")
    if not registry or not catalog:
        return
    corpora = {
        row["id"]: row["label"] for row in catalog["corpora"] if row["available"]
    }
    if not corpora:
        st.warning("No configured retrieval corpus is available.")
        return
    chosen = settings_form(registry, "play")
    corpus = choose("Corpus", corpora, "play_corpus", "sample")
    with st.form("question"):
        question = st.text_area(
            "Question",
            value="What is the spatial resolution of Sentinel-2 Band 8?",
            max_chars=1500,
        )
        submitted = st.form_submit_button("Run query", type="primary")
    if submitted and question.strip():
        with st.spinner("Retrieving and generating locally"):
            result = request(
                "POST",
                "/v1/query",
                {"question": question, "corpus": corpus, "settings": chosen},
            )
        if result:
            st.session_state["play_result"] = result
    if st.session_state.get("play_result"):
        result_view(st.session_state["play_result"], "play")
    else:
        st.info("Run a question to see its answer, citations, and execution trace.")


def launch_job(dataset, configs, *, kind="benchmark", key, trials=3):
    job = request(
        "POST",
        "/v1/jobs",
        {
            "kind": kind,
            "dataset": dataset,
            "settings": configs,
            "case_limit": 2,
            "timeout_seconds": 120,
            "max_llm_calls": 18,
            "trials": trials,
        },
    )
    if job:
        st.session_state[key] = job["id"]
        st.success(f"Queued {kind} job {job['id'][:8]}.")
    return job


@st.fragment(run_every="4s")
def job_status(identity, key):
    row = get(f"/v1/jobs/{identity}", display=False)
    if not row:
        return
    st.caption(f"{row['kind'].title()} · {row['status']} · {row['id'][:8]}")
    cases = row["completed_cases"] + row["failed_cases"]
    st.progress(
        min(1.0, cases / row["planned_cases"]) if row.get("planned_cases") else 0.0,
        text=f"{cases} processed · {row['failed_cases']} failed",
    )
    if row.get("error"):
        st.warning(row["error"])
    if row["status"] in {"queued", "running"} and st.button(
        "Cancel job", key=f"{key}_cancel"
    ):
        request("POST", f"/v1/jobs/{identity}/cancel")
        st.rerun(scope="fragment")
    if row.get("resumable") and st.button("Resume job", key=f"{key}_resume"):
        request("POST", f"/v1/jobs/{identity}/resume")
        st.rerun(scope="fragment")


def architecture_lab():
    heading(
        "Architecture Lab",
        "Compare the same question with shared corpus, models, and retrieval settings.",
    )
    registry, catalog = get("/v1/registry"), get("/v1/catalog")
    if not registry or not catalog:
        return
    available = names(registry["architectures"], available=True)
    selected = st.multiselect(
        "Architectures",
        available,
        default=[name for name in ("dense", "sparse") if name in available],
        max_selections=4,
        format_func=lambda name: available[name],
    )
    chosen = settings_form(registry, "lab", architecture=False)
    corpora = {
        row["id"]: row["label"] for row in catalog["corpora"] if row["available"]
    }
    if not corpora:
        st.warning("No configured corpus is available.")
        return
    corpus = choose("Corpus", corpora, "lab_corpus", "sample")
    with st.form("comparison"):
        question = st.text_area(
            "Shared question",
            value="What is the spatial resolution of Sentinel-2 Band 8?",
            max_chars=1500,
        )
        compare = st.form_submit_button(
            "Run comparison", type="primary", disabled=len(selected) < 2
        )
    if compare and question.strip():
        with st.spinner("Running configurations sequentially"):
            result = request(
                "POST",
                "/v1/compare",
                {
                    "question": question,
                    "corpus": corpus,
                    "settings": chosen,
                    "architectures": selected,
                },
            )
        if result:
            st.session_state["lab_result"] = result
    if comparison := st.session_state.get("lab_result"):
        measured = []
        for start in range(0, len(comparison["results"]), 2):
            pair = comparison["results"][start : start + 2]
            for col, row in zip(st.columns(len(pair)), pair, strict=True):
                with col:
                    st.subheader(
                        available.get(row["architecture"], row["architecture"])
                    )
                    if row["result"]:
                        result_view(row["result"], row["architecture"])
                        item = row["result"]
                        measured.append(
                            {
                                "Architecture": row["architecture"],
                                "Latency ms": item["timings"]["total_ms"],
                                "LLM calls": item["execution"]["llm_calls"],
                                "Output tokens": item["execution"].get("output_tokens")
                                if item["execution"].get("token_usage_complete")
                                else None,
                            }
                        )
                    else:
                        st.warning(row["error"])
        rows_table(measured)
        st.caption(
            "An ad hoc question has no reference-based score. Use a development benchmark for measured retrieval and answer metrics."
        )
    st.subheader("Development benchmark")
    dataset = choose(
        "Dataset", development_datasets(catalog), "lab_dataset", "challenge"
    )
    if st.button("Queue benchmark", disabled=not selected):
        launch_job(
            dataset,
            [chosen | {"architecture": name} for name in selected],
            key="lab_job",
        )
    if identity := st.session_state.get("lab_job"):
        job_status(identity, "lab")
        if evaluation := get(f"/v1/runs/{identity}/evaluation", display=False):
            rows_table(
                [
                    {
                        "Architecture": row["experiment"],
                        "Dataset": row["dataset"],
                        "Metric": row["metric"],
                        "Mean": row["mean"],
                    }
                    for row in evaluation["aggregates"]
                    if row.get("mean") is not None
                    and row["section"] in {"deterministic", "llm_judge"}
                ],
                empty="Benchmark scores will appear after evaluation.",
            )


def development_datasets(catalog):
    return {
        row["id"]: row["id"].upper()
        for row in catalog["datasets"]
        if row["id"] == "challenge" or row["counts"].get("validation")
    }


def model_lab():
    heading(
        "Model Lab",
        "Compare available models or chunking strategies on the same development cases.",
    )
    registry, catalog = get("/v1/registry"), get("/v1/catalog")
    if not registry or not catalog:
        return
    rows_table(
        [
            {
                "Model": row["label"],
                "Available": {True: "Yes", False: "Unavailable", None: "N/A"}[
                    row["available"]
                ],
                "Backend": row["backend"],
                "Revision": row["revision"],
            }
            for row in registry["embeddings"] + registry["generators"]
        ]
    )
    base = settings_form(registry, "model")
    axis = st.radio(
        "Comparison axis", ["Embedding", "Generation", "Chunking"], horizontal=True
    )
    field = axis.casefold()
    options = (
        names(
            registry["embeddings" if axis == "Embedding" else "generators"],
            available=True,
        )
        if axis != "Chunking"
        else {name: name for name in registry["chunking"]}
    )
    values = st.multiselect(
        "Configurations",
        options,
        default=list(options)[:2],
        max_selections=4,
        format_func=lambda x: options[x],
        key=f"axis_{axis}",
    )
    dataset = choose(
        "Dataset", development_datasets(catalog), "model_dataset", "challenge"
    )
    if st.button("Queue model comparison", type="primary", disabled=len(values) < 2):
        launch_job(
            dataset, [base | {field: value} for value in values], key="model_job"
        )
    if identity := st.session_state.get("model_job"):
        job_status(identity, "model")
        if detail := get(f"/v1/runs/{identity}", display=False):
            st.json(detail["summaries"], expanded=False)


def evaluation():
    heading(
        "Evaluation", "Inspect measured retrieval, grounding, and failures by dataset."
    )
    runs = get("/v1/runs") or []
    if not runs:
        st.info(
            "Complete a development or validation benchmark to create evaluation results."
        )
        return
    selected = choose(
        "Run", {run["id"]: f"{run['id']} · {run['kind']}" for run in runs}, "eval_run"
    )
    run = next(row for row in runs if row["id"] == selected)
    dataset = choose(
        "Dataset",
        {"all": "All available datasets", **{item: item for item in run["datasets"]}},
        "eval_dataset",
    )
    params = {"dataset": dataset} if dataset != "all" else {}
    result = get(f"/v1/runs/{selected}/evaluation", params=params)
    if not result:
        return
    st.caption(
        "Native LLM judge scores are labelled separately. N/A indicates an unavailable or inapplicable measurement."
    )
    for col, fmt in zip(st.columns(2), ("csv", "json"), strict=True):
        data = get(
            f"/v1/runs/{selected}/export",
            params=params | {"format": fmt},
            raw=True,
            display=False,
        )
        if data:
            col.download_button(f"Download {fmt.upper()}", data, f"evaluation.{fmt}")
    categories = [
        "Retrieval and answers",
        "Judge and grounding",
        "Abstention",
        "Latency and tokens",
        "Cases",
    ]
    rows = result["aggregates"]
    for tab, section in zip(
        st.tabs(categories),
        ("deterministic", "llm_judge", "abstention", "efficiency", "cases"),
        strict=True,
    ):
        with tab:
            if section == "cases":
                for index, item in enumerate(result["cases"]):
                    with st.expander(
                        f"{item['case_id']} · {item['experiment']}"
                        + (" · Failed" if item.get("failure") else "")
                    ):
                        if item.get("failure"):
                            st.warning(item["failure"])
                        else:
                            st.text(item.get("question", ""))
                            st.text(f"Answer: {item.get('answer')}")
                            st.text(f"Reference: {item.get('reference')}")
                            st.caption(item.get("review_status", ""))
                            st.json(item.get("scores", {}), expanded=False)
                if not result["cases"]:
                    st.info("No case predictions are available for this selection.")
                continue
            section_rows = [row for row in rows if row["section"] == section]
            if section == "abstention":
                for key in sorted(
                    {(row["experiment"], row["dataset"]) for row in section_rows}
                ):
                    values = {
                        row["metric"]: row.get("mean")
                        for row in section_rows
                        if (row["experiment"], row["dataset"]) == key
                    }
                    keys = (
                        "true_negative",
                        "false_positive",
                        "false_negative",
                        "true_positive",
                    )
                    if all(values.get(name) is not None for name in keys) and sum(
                        values[name] for name in keys
                    ):
                        grid = [
                            [values[keys[0]], values[keys[1]]],
                            [values[keys[2]], values[keys[3]]],
                        ]
                        st.caption(" · ".join(key))
                        chart(
                            go.Figure(
                                go.Heatmap(
                                    z=grid,
                                    x=["Answered", "Abstained"],
                                    y=["Answerable", "Unanswerable"],
                                    text=grid,
                                    texttemplate="%{text}",
                                    colorscale="Teal",
                                )
                            ),
                            key="heat_" + "_".join(key),
                        )
            else:
                keys = sorted(
                    {
                        row["metric"]
                        for row in section_rows
                        if row.get("mean") is not None
                    }
                )
                if keys:
                    selected_metric = st.selectbox(
                        "Metric", keys, key=f"metric_{section}"
                    )
                    points = [
                        row
                        for row in section_rows
                        if row["metric"] == selected_metric
                        and row.get("mean") is not None
                    ]
                    chart(
                        go.Figure(
                            go.Bar(
                                x=[
                                    f"{row['experiment']} · {row['dataset']}"
                                    for row in points
                                ],
                                y=[row["mean"] for row in points],
                                marker_color="#55dac6",
                            )
                        ),
                        key=f"chart_{section}",
                    )
                if section == "efficiency":
                    for key in ("query_ms", "output_tokens"):
                        points = [
                            item.get("scores", {}).get("efficiency", {}).get(key)
                            for item in result["cases"]
                        ]
                        points = [point for point in points if point is not None]
                        if points:
                            chart(
                                go.Figure(
                                    go.Histogram(x=points, marker_color="#8fafff")
                                ).update_xaxes(title_text=key.replace("_", " ")),
                                key=f"hist_{key}",
                            )
            rows_table(section_rows, empty="No measured results in this category.")


def experiments():
    heading(
        "Experiments",
        "Track jobs, inspect run settings, and open local tracking artifacts.",
    )
    jobs = get("/v1/jobs") or []
    if jobs:
        identity = choose(
            "Job",
            {
                row["id"]: f"{row['id'][:8]} · {row['kind']} · {row['status']}"
                for row in jobs
            },
            "experiment_job",
        )
        job_status(identity, "experiments")
    runs = get("/v1/runs") or []
    if not runs:
        st.info("Run history appears after a local comparison finishes.")
        return
    chosen = choose(
        "Run history",
        {run["id"]: f"{run['id']} · {run['kind']}" for run in runs},
        "experiment_run",
    )
    track_url = os.getenv("RAGLAB_MLFLOW_LINK", "http://127.0.0.1:5000")
    st.link_button("Open local MLflow", track_url)
    detail = get(f"/v1/runs/{chosen}")
    if detail:
        st.caption(f"Parent run {detail['run'].get('mlflow_parent') or 'N/A'}")
        rows_table(
            [
                {
                    "Configuration": name,
                    "Status": item.get("status"),
                    "Fingerprint": item.get("configuration_fingerprint"),
                    "MLflow child": detail["mlflow_children"].get(name),
                }
                for name, item in detail["summaries"].items()
            ]
        )
        metrics = []
        for name, item in detail["summaries"].items():
            for dataset, summary in (item.get("datasets") or {}).items():
                values = summary.get("deterministic", {})
                metrics.append(
                    {
                        "Configuration": name,
                        "Dataset": dataset,
                        "Cases": summary.get("count"),
                        "MRR": values.get("reciprocal_rank", {}).get("mean"),
                        "Evidence group recall": values.get(
                            "evidence_group_recall_at_k", {}
                        ).get("mean"),
                    }
                )
        rows_table(metrics, empty="No aggregate metrics are available.")
        for fmt in ("json", "csv"):
            content = get(
                f"/v1/runs/{chosen}/export",
                params={"format": fmt},
                raw=True,
                display=False,
            )
            if content:
                st.download_button(
                    f"Download {fmt.upper()} artifact", content, f"{chosen}.{fmt}"
                )
        with st.expander("Recorded settings and model revisions"):
            st.json(detail["summaries"], expanded=False)


def optimization():
    heading(
        "Optimization",
        "Inspect bounded retrieval-only Optuna studies and observed Pareto choices.",
    )
    studies = get("/v1/studies") or []
    if studies:
        chosen = choose("Study", {row["id"]: row["title"] for row in studies}, "study")
        study = next(row for row in studies if row["id"] == chosen)
        trials = study["trials"]
        figure = go.Figure()
        for idx, objective in enumerate(study["objectives"]):
            valid = [row for row in trials if row.get("values")]
            figure.add_trace(
                go.Scatter(
                    x=[row["number"] for row in valid],
                    y=[row["values"][idx] for row in valid],
                    name=objective,
                    mode="lines+markers",
                    visible=True if idx == 0 else "legendonly",
                )
            )
        chart(figure.update_xaxes(title_text="Trial"), "study_history")
        if len(study["objectives"]) > 1 and study["pareto"]:
            points = [row for row in study["pareto"] if row.get("values")]
            chart(
                go.Figure(
                    go.Scatter(
                        x=[row["values"][0] for row in points],
                        y=[row["values"][-1] for row in points],
                        text=[str(row["trial"]) for row in points],
                        mode="markers+text",
                        textposition="top center",
                        marker={"size": 12, "color": "#55dac6"},
                    )
                ).update_layout(
                    xaxis_title=study["objectives"][0],
                    yaxis_title=study["objectives"][-1],
                ),
                "pareto",
            )
        rows_table(trials)
        for row in study["pareto"]:
            with st.expander(f"Observed Pareto configuration · trial {row['trial']}"):
                st.json(row, expanded=False)
    else:
        st.info("Completed local studies will appear here.")
    st.subheader("Development study")
    catalog = get("/v1/catalog")
    if catalog:
        arch = st.selectbox(
            "Retrieval architecture",
            ["dense", "sparse", "hybrid", "hybrid-rerank", "parent-child", "graph"],
        )
        dataset = choose(
            "Dataset", development_datasets(catalog), "opt_dataset", "challenge"
        )
        trials = st.slider("Trial budget", 1, 5, 3)
        if st.button("Queue retrieval-only optimization", type="primary"):
            launch_job(
                dataset,
                [{"architecture": arch}],
                kind="optimization",
                key="opt_job",
                trials=trials,
            )
    if identity := st.session_state.get("opt_job"):
        job_status(identity, "opt")


def datasets():
    heading(
        "Datasets",
        "Corpus versions, evidence provenance, and benchmark split boundaries.",
    )
    catalog = get("/v1/catalog")
    if not catalog:
        return
    rows_table(
        [
            {
                "Dataset": row["id"],
                "Development": row["counts"].get("development"),
                "Validation": row["counts"].get("validation"),
                "Held-out count": row["counts"].get("held-out"),
                "License": row["rights"],
                "Notes": row["notice"],
            }
            for row in catalog["datasets"]
        ]
    )
    st.caption(
        "Held-out counts are metadata. The dashboard exposes development and validation evidence only."
    )
    for row in catalog["datasets"]:
        with st.expander(f"{row['id']} fingerprints"):
            st.json(
                {"dataset": row["fingerprints"], "corpus": row["corpus_fingerprints"]}
            )
    for row in catalog["corpora"]:
        st.subheader(row["label"])
        if not row["available"]:
            st.info("Local corpus files are unavailable.")
            continue
        st.caption(
            f"{row['documents']} retrieval documents · fingerprint {row['fingerprint']}"
        )
        if row.get("canonical_documents") is not None:
            st.caption(
                f"{row['canonical_documents']} canonical documents · {row.get('rights_excluded', 'N/A')} rights exclusions · warning-flagged material is outside retrieval."
            )
        rows_table(
            row.get("sources") or [],
            column_config={"url": st.column_config.LinkColumn("Source URL")},
        )


@st.fragment(run_every="8s")
def system_readings():
    data = get("/v1/system")
    if not data:
        return
    columns = st.columns(4)
    columns[0].metric("CPU", metric(data["cpu_percent"], "%"))
    memory = data["memory_used_bytes"]
    columns[1].metric(
        "RAM used", metric(memory / 2**30 if memory is not None else None, " GiB")
    )
    cache = data["cache_bytes"]
    columns[2].metric(
        "Cache size", metric(cache / 2**20 if cache is not None else None, " MiB")
    )
    disk = data["disk_free_bytes"]
    columns[3].metric(
        "Disk free", metric(disk / 2**30 if disk is not None else None, " GiB")
    )
    st.caption(
        f"API online · Ollama {'online' if data['ollama'] else 'unavailable'} · MLflow {'online' if data['mlflow'] else 'unavailable'}"
    )
    st.subheader("GPU and VRAM")
    rows_table(data["gpu"], empty="GPU telemetry is N/A in this environment.")
    st.subheader("Job queue")
    rows_table(
        [{"State": state, "Jobs": count} for state, count in data["jobs"].items()],
        empty="No local jobs have been submitted.",
    )


def system():
    heading(
        "System Monitor", "Live resource and service measurements from the API host."
    )
    system_readings()
