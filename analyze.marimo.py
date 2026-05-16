import marimo

__generated_with = "0.13.0"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import pacmap
    from PIL import Image
    import base64
    from io import BytesIO
    from pathlib import Path
    return BytesIO, Image, base64, go, mo, np, pacmap, pd, px


@app.cell
def _(np, pd):
    embeddings_raw = np.load("embeddings.npy")
    metadata = pd.read_csv("frame_data.csv")
    print(f"Loaded {len(metadata)} frames, embeddings: {embeddings_raw.shape}")
    return embeddings_raw, metadata


@app.cell
def _(embeddings_raw, pacmap):
    # PaCMAP: 著者と同じパラメータ
    reducer = pacmap.PaCMAP(n_components=2, n_neighbors=10, random_state=42)
    coords = reducer.fit_transform(embeddings_raw)
    return coords, reducer


@app.cell
def _(mo):
    color_col = mo.ui.dropdown(
        options=["event_prob", "loss", "time_to_event", "time_to_alert"],
        value="event_prob",
        label="色分け",
    )
    filter_event_only = mo.ui.checkbox(label="イベントフレームのみ表示")
    prob_threshold = mo.ui.slider(
        0.0, 1.0, step=0.05, value=0.5, label="確率しきい値（強調表示）"
    )
    return color_col, filter_event_only, prob_threshold


@app.cell
def _(color_col, filter_event_only, mo, prob_threshold):
    mo.hstack([color_col, filter_event_only, prob_threshold], gap=2)


@app.cell
def _(color_col, coords, filter_event_only, metadata, mo, px):
    df_plot = metadata.copy()
    df_plot["x"] = coords[:, 0]
    df_plot["y"] = coords[:, 1]

    # フィルタ
    if filter_event_only.value:
        df_plot = df_plot[df_plot["has_event"] == True]

    fig = px.scatter(
        df_plot,
        x="x",
        y="y",
        color=color_col.value,
        hover_data=["video_id", "frame_number", "event_prob", "event_occurs", "time_to_event"],
        color_continuous_scale="RdYlGn_r",
        title="Embedding Space",
        opacity=0.6,
    )
    fig.update_traces(marker=dict(size=3))
    fig.update_layout(height=600, margin=dict(l=0, r=0, t=40, b=0))

    plot = mo.ui.plotly(fig)
    return df_plot, fig, plot


@app.cell
def _(plot):
    plot


@app.cell
def _(BytesIO, Image, base64, metadata, mo, plot, prob_threshold):
    selected = plot.value

    if selected is not None and len(selected) > 0:
        idx = selected[0]["pointIndex"]
        row = metadata.iloc[idx]

        # ── メタデータ表示 ─────────────────────────────────
        pred = float(row["event_prob"])
        label = bool(row["event_occurs"])
        is_fp = pred >= prob_threshold.value and not label
        is_fn = pred < (1 - prob_threshold.value) and label

        if is_fp:
            status = "⚠️ False Positive（予測: 衝突あり / 正解: なし）"
        elif is_fn:
            status = "⚠️ False Negative（予測: 衝突なし / 正解: あり）"
        else:
            status = "✅ 正常"

        info = mo.md(f"""
### {status}
| 項目 | 値 |
|---|---|
| Video ID | `{row['video_id']}` |
| Frame | {row['frame_number']} |
| 予測確率 | **{pred:.3f}** |
| ラベル (event_occurs) | {label} |
| time_to_event | {row['time_to_event']:.2f}s |
| time_to_alert | {row['time_to_alert']:.2f}s |
| has_event | {row['has_event']} |
| loss | {row['loss']:.4f} |
        """)

        # ── フレーム画像 ────────────────────────────────────
        frame_path = row["frame"]
        try:
            img = Image.open(frame_path).resize((448, 448))
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=85)
            img_b64 = base64.b64encode(buf.getvalue()).decode()
            img_html = mo.Html(f'<img src="data:image/jpeg;base64,{img_b64}" style="border-radius:8px"/>')
        except Exception as e:
            img_html = mo.md(f"画像を読み込めません: {e}")

        mo.vstack([info, img_html])
    else:
        mo.callout(mo.md("← 散布図の点をクリックするとフレームが表示されます"), kind="info")


@app.cell
def _(mo):
    mo.md("---\n## 重み・削除の編集")


@app.cell
def _(metadata, mo):
    # 高ロスのサンプル上位N件を表示
    top_n = mo.ui.slider(10, 200, step=10, value=50, label="高ロスフレーム 上位N件")
    return (top_n,)


@app.cell
def _(metadata, mo, top_n):
    high_loss = (
        metadata.nlargest(top_n.value, "loss")[
            ["video_id", "frame_number", "event_prob", "event_occurs", "time_to_event", "loss", "weight"]
        ]
        .reset_index(drop=True)
    )
    mo.vstack([top_n, mo.ui.table(high_loss)])


@app.cell
def _(mo):
    mo.md("### 重みをCSVにエクスポート")


@app.cell
def _(metadata, mo):
    # 高確率FPの重みを0にする簡易操作
    fp_threshold = mo.ui.slider(0.5, 1.0, step=0.05, value=0.9, label="FP削除しきい値（予測確率）")
    export_btn = mo.ui.button(label="💾 weights.csv を保存")
    return export_btn, fp_threshold


@app.cell
def _(export_btn, fp_threshold, metadata, mo):
    mo.hstack([fp_threshold, export_btn])

    if export_btn.value:
        out = metadata[["video_id", "frame_number", "frame", "event_occurs", "weight"]].copy()
        # 高確率FP → weight=0（削除候補）
        fp_mask = (metadata["event_prob"] >= fp_threshold.value) & (~metadata["event_occurs"].astype(bool))
        out.loc[fp_mask, "weight"] = 0.0
        out.to_csv("weights.csv", index=False)
        mo.callout(mo.md(f"✅ `weights.csv` を保存しました（FP削除: {fp_mask.sum()} フレーム）"), kind="success")
    else:
        mo.md("")


if __name__ == "__main__":
    app.run()
