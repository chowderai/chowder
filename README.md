<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://chowder.ai/assets/chowder-readme-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="https://chowder.ai/assets/chowder-readme-banner.png">
    <img src="https://chowder.ai/assets/chowder-readme-banner.png" alt="Chowder cat mascot and wordmark" width="100%">
  </picture>
  <br>
    <a href="https://github.com/chowderai/chowder/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green.svg" alt="License: Apache 2.0" height="20"></a>
    <a href="https://pypi.org/project/chowder"><img src="https://img.shields.io/pypi/v/chowder.svg" alt="Chowder on PyPI" height="20"></a>
  <br>
    <a href="https://chowder.ai">Website</a> ·
    <a href="https://docs.chowder.ai">Docs</a> ·
    <a href="https://chowder.ai/blog">Blog</a> ·
    <a href="https://x.com/chowderai">X</a> ·
    <a href="https://www.linkedin.com/company/chowderai">LinkedIn</a> ·
    <a href="https://discord.chowder.ai">Discord</a>
</div>

## Chowder

Chowder is an AI-native SQL engine for multimodal data analytics.

Run SQL on documents, text, images, video, audio, and more. AI inference is part of the query plan.

## Quickstart

Install Chowder with [uv](https://docs.astral.sh/uv/getting-started/installation/) on macOS or Linux.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install chowder
```

Start querying multimodal data with SQL. This example uses `read_documents()` to parse PDF pages and `infer()` to return a `BOOLEAN` answer for each page.

```python
import chowder

SQL = """
SELECT
    source,
    page_number,
    content, -- Parsed PDF page in Markdown
    blocks, -- Layout regions with text and bounding boxes
    infer(
        content,
        'Does this page explain the business reasons behind declining revenue?',
        BOOLEAN -- Return a typed Boolean answer
    ) AS inference
FROM read_documents('hf://buckets/chowderai/chowder-demo/pdf/data/*.pdf')
WHERE source LIKE '%att-management-discussion-and-analysis-2020.pdf'
AND tokens(content) < 2048 -- Filter by model token count
LIMIT 5;
"""

relation = chowder.sql(SQL)  # Executable query plan

# Stream Arrow batches
for batch in relation:
    print(batch)

# Or materialize as a DataFrame
result = relation.to_polars()
```

Define the AI output schema using native SQL types such as `BOOLEAN`, `STRUCT`, `ARRAY`, and `ENUM`.
Results from `infer()` include [field-level confidence scores](https://docs.chowder.ai/concepts/confidence).

```sql
SELECT
    convo_id,
    infer(
        convo_transcript,
        'Analyze this customer support conversation.',
        STRUCT<
            resolution ENUM('resolved', 'unresolved', 'escalated'), -- Constrain the allowed labels
            sentiment ENUM('positive', 'neutral', 'negative'),
            summary VARCHAR,
            action_items ARRAY<VARCHAR>
        >
    ).output AS analysis
FROM read_parquet('hf://datasets/chowderai/cust-convo/data/*.parquet')
WHERE convo_id = 21569;
```

Create embeddings from text and images in a shared vector space with `embed()`.

```sql
SELECT
    title,
    embed(content).output AS embedding
FROM read_parquet('hf://buckets/chowderai/chowder-demo/parquet/data/amazon-reviews/*.parquet')
LIMIT 3;
```

```sql
SELECT
    source,
    embed(image).output AS embedding
FROM read_images('hf://buckets/chowderai/chowder-demo/image/data/amazon-products/drinking-cup/*.jpg')
LIMIT 3;
```

Try Chowder’s [table functions](https://docs.chowder.ai/reference/table-functions/overview) on real datasets.

```sql
SELECT * FROM read_documents('hf://buckets/chowderai/chowder-demo/pdf/data/*.pdf') LIMIT 5;
SELECT * FROM read_images('hf://buckets/chowderai/chowder-demo/image/data/misc/*.jpg') LIMIT 5;
SELECT * FROM read_videos('hf://buckets/chowderai/chowder-demo/video/data/*.mp4') LIMIT 5;
SELECT * FROM read_audio('hf://buckets/chowderai/chowder-demo/audio/data/*.mp3') LIMIT 5;
SELECT * FROM read_mcap('hf://buckets/chowderai/chowder-demo/mcap/data/road-spray-car-following.mcap') LIMIT 5;
SELECT * FROM read_parquet('hf://datasets/chowderai/cust-convo/data/*.parquet') LIMIT 5;
```

Explore Chowder’s [column functions](https://docs.chowder.ai/reference/column-functions/overview) for inference, tokenization, and vector operations, including finding each row’s nearest neighbors and clustering similar rows.

## Command line

Install the Chowder CLI:

```bash
uv tool install chowder
```

Run SQL from a query, file, or piped input:

```bash
chowder sql "SELECT 42 AS answer"
chowder sql --file query.sql --format jsonl
echo 'SELECT 42 AS answer' | chowder sql
```

Run `chowder --help` for available commands and options.

## Local MCP server

[Install the Chowder CLI](#command-line) and add Chowder to your MCP client’s configuration:

```json
{
  "mcpServers": {
    "chowder": {
      "command": "chowder",
      "args": ["mcp"]
    }
  }
}
```

The Chowder MCP `query` tool lets your AI agent run SQL using your local filesystem access and credentials.

## Query data where it lives

Read data directly from local disk or remote storage using your existing credentials and permissions.

Supported remote data sources include:

- Hugging Face datasets and buckets
- Amazon S3
- Google Cloud Storage
- Azure Blob Storage
- Direct HTTPS URLs

See the [data sources documentation](https://docs.chowder.ai/reference/sources/overview) for more details.

When you query a PyArrow file dataset, PyArrow reads the selected fragments
with your schema, filesystem and format options. Chowder requests the columns
needed by the query and forwards supported partition filters. DataFusion
evaluates the remaining SQL.

**Keep files stable while using a PyArrow dataset or scanner.** Arrow can
retain file metadata and row-group selections across reads. After any file
or partition change, construct a new dataset (including any union children
or metadata manifest) and issue a new SQL query. Reusing an old dataset or
saved relation after replacement can return stale or incomplete results.
Chowder cannot reliably detect these changes.

For example, refresh a Python input after publishing a new generation of files.

```python
import pyarrow.dataset as ds

parts = ds.dataset("reports", format="parquet")
with engine.sql("SELECT sum(amount) FROM parts") as result:
    total = result.to_arrow_table()
```

For queries that need fresh file discovery on each execution, use native
SQL readers such as `read_parquet`. They support version-aware footer reuse
and predicate pruning.

SQL reads a PyArrow `Scanner` lazily with the caller's filter and projection. A
dataset-backed scanner can run again. Create a fresh `Scanner.from_batches` for
each scan of a one-shot source.

PyArrow controls read-ahead. A paused threaded scanner can buffer about 1 GiB
even with `batch_readahead=0`. Chowder checks for cancellation when a read
returns. PyArrow can drain a `use_threads=False` scanner during cleanup, even
with `LIMIT`. For open-ended sources or strict pull-by-pull control, pass the
original `RecordBatchReader` directly.

## Why Chowder?

Chowder brings AI directly into SQL so you can analyze multimodal datasets with the query language you already know and love.

- AI is part of the query plan — Inference returns native SQL types you can filter, join, and aggregate. Chowder optimizes the query plan to avoid unnecessary AI compute.
- Local first, built to scale — Run on your machine with inference accelerated by Apple Silicon or NVIDIA GPUs. Offload AI compute to Chowder Cloud for fast and cost-efficient inference at scale.
- Your data, your control — Query data where it lives with your existing credentials and permissions. No data migration required.
- Built for analytical inference — Run task-specific models optimized for high-throughput batch inference across large datasets.

## Chowder architecture

Introducing AI-native OLAP for multimodal data. [Explore the architecture](https://docs.chowder.ai/concepts/architecture).

Chowder’s core engine is written in Rust and built on [Apache Arrow](https://arrow.apache.org/) and [Apache DataFusion](https://datafusion.apache.org/).

![Chowder architecture: multimodal data flows through a columnar SQL engine into typed Arrow results, with local or remote AI compute](https://raw.githubusercontent.com/chowderai/chowder/fb03dadab2c4d9fca41f8d868b00ccd2815e9497/assets/chowder-architecture.png)

## Chowder SQL functions

### Table functions

| Function | Description |
| --- | --- |
| [`read_documents()`](https://docs.chowder.ai/reference/table-functions/read-documents) | Parse PDFs into Markdown and layout blocks, one row per page |
| [`read_images()`](https://docs.chowder.ai/reference/table-functions/read-images) | Read images and their metadata, one row per image |
| [`read_videos()`](https://docs.chowder.ai/reference/table-functions/read-videos) | Extract video frames and transcribe audio, one row per time window |
| [`read_audio()`](https://docs.chowder.ai/reference/table-functions/read-audio) | Transcribe audio, one row per time window |
| [`read_mcap()`](https://docs.chowder.ai/reference/table-functions/read-mcap) | Read robotics messages and camera frames from MCAP files, one row per message |
| [`read_parquet()`](https://docs.chowder.ai/reference/table-functions/read-parquet) | Read Parquet files, one SQL row per source row |
| [`read_text()`](https://docs.chowder.ai/reference/table-functions/read-text) | Read text and log files, one row per line |
| [`read_json()`](https://docs.chowder.ai/reference/table-functions/read-json) | Read line-delimited JSON (`.json` or `.jsonl`), one row per JSON object |
| [`read_csv()`](https://docs.chowder.ai/reference/table-functions/read-csv) | Read CSV files, one row per record |

### Column functions

| Function | Description |
| --- | --- |
| [`infer()`](https://docs.chowder.ai/reference/column-functions/infer) | Run a prompt on text or images and get typed responses |
| [`embed()`](https://docs.chowder.ai/reference/column-functions/embed) | Embed text and images in a shared vector space |
| [`tokens()`](https://docs.chowder.ai/reference/column-functions/tokens) | Count tokens in text using a model’s tokenizer |
| [`tokenize()`](https://docs.chowder.ai/reference/column-functions/tokenize) | Split text into tokens using a model’s tokenizer |
| [`neighbors()`](https://docs.chowder.ai/reference/column-functions/neighbors) | Find each row’s nearest neighbors in vector space |
| [`clusterize()`](https://docs.chowder.ai/reference/column-functions/clusterize) | Cluster similar rows in vector space |
| [`sim()`](https://docs.chowder.ai/reference/column-functions/sim) | Compute cosine similarity between vectors |

See the [models documentation](https://docs.chowder.ai/concepts/models) for the models used in Chowder.

## Chowder Cloud

Offload AI compute to dedicated GPUs for fast and cost-efficient analytical inference at
scale. SQL execution and result caching stay in your application.

To enable remote compute, use the endpoint and token from your Cloud dashboard.

```bash
export CHOWDER_REMOTE=1
export CHOWDER_API_URL="<your Cloud endpoint>"
export CHOWDER_API_TOKEN="<your Cloud token>"
```

See the [Chowder Cloud documentation](https://docs.chowder.ai/cloud/quickstart) for more details.

## Contributing

See the [contribution guidelines](https://github.com/chowderai/chowder/blob/main/CONTRIBUTING.md) for source development instructions and the contributor license agreement requirement.

## License and attribution

Chowder is licensed under the
[Apache License 2.0](https://github.com/chowderai/chowder/blob/main/LICENSE). Redistributed copies must preserve the applicable
license and attribution notices. See [NOTICE](https://github.com/chowderai/chowder/blob/main/NOTICE) and
[third-party notices](https://github.com/chowderai/chowder/blob/main/THIRD_PARTY_NOTICES.txt).
Third-party components retain their own copyrights and license terms.

Copyright 2026 Queryboost Inc. DBA Chowder AI
