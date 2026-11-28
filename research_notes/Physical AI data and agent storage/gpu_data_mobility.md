# GPU Data Mobility: Moving and Serving AI Training Data, Checkpoints and Weights to Rented GPUs Across Clouds ("Data Follows the GPUs")

Research date: November 2026. Method: about 20 web searches, mostly 2025–2026 sources. Access limits: WebFetch failed with DNS/allowlist errors for storagereview.com and docs.skypilot.co, so I stopped fetching full pages and worked from search-result content. Many figures below come from search summaries of vendor pages and should be checked against the live pages before publication. I flag vendor claims as such.

## Q1. Egress and data-transfer costs: hyperscalers vs R2 / Tigris / B2 / Wasabi; neocloud storage offerings and limits

### Takeaway
Hyperscalers still charge about $0.085–0.12/GB for internet egress. That is roughly $900–1,100 per 10 TB moved, so pulling a 1 PB corpus out of a hyperscaler once costs on the order of $50k–90k after volume tiers (my estimate). R2, Tigris, Wasabi and the neoclouds (CoreWeave, RunPod, Nebius networking) charge zero or near-zero egress. Backblaze B2 is free only up to 3x stored volume. The zero-egress tier is now crowded, so egress alone no longer sets vendors apart. What still separates them is per-GPU throughput, multi-region placement and cross-cloud acceleration.

### Cited Findings
**Hyperscalers**
- First-tier internet egress (first 10 TB/mo): AWS $0.09/GB, Azure $0.087/GB, GCP Premium $0.12/GB, GCP Standard $0.085/GB. Discounts start above 50 TB. At 10 TB/month, base egress is about $913 on AWS, $882 on Azure, $1,137 on GCP and $0 on R2. These are aggregator figures marked "verified 2026-06", not provider pages — [egresscost.com](https://egresscost.com/); [gpuperhour.com egress reference 2026](https://gpuperhour.com/reference/data-egress)

**Alternative object stores**
- Cloudflare R2: $0.015/GB-mo Standard, $0.01/GB-mo Infrequent Access, free internet egress. Class A operations cost $4.50 per million and Class B $0.36 per million — [tech-insider R2 vs S3 vs B2 2026](https://tech-insider.org/cloudflare-r2-vs-s3-vs-backblaze-b2-2026); [egresscost.com](https://egresscost.com/)
- Backblaze B2: about $6.95/TB-mo ($0.00695/GB). Egress is free up to 3x average monthly storage and $0.01/GB beyond that — [tech-insider B2 vs GCS vs Azure 2026](https://tech-insider.org/backblaze-b2-vs-google-cloud-vs-azure-blob-2026/)
- Wasabi: about $0.00699/GB-mo with $0 egress, subject to a fair-use policy. Sources describe the terms as conditional — [tech-insider](https://tech-insider.org/cloudflare-r2-vs-s3-vs-backblaze-b2-2026); [Cherry Servers: free-egress providers](https://www.cherryservers.com/blog/free-egress-cloud-providers)
- Tigris storage tiers:
  - Standard: $0.02/GB-mo per region (a 2-region bucket costs $0.04).
  - Infrequent Access: $0.01/GB-mo with a 30-day minimum and $0.01/GB retrieval.
  - Archive: $0.004/GB-mo with a 90-day minimum.
  - Archive Instant Retrieval: $0.004/GB-mo with $0.03/GB retrieval.
  - Data transfer: $0.00/GB.
  - Requests: Class A $0.005 per 1,000, Class B $0.0005 per 1,000.
  - Free tier: 5 GB.
  - Sources: [Tigris pricing](https://www.tigrisdata.com/pricing.md); [Tigris docs pricing](https://www.tigrisdata.com/docs/pricing)

**Neocloud storage**
- CoreWeave AI Object Storage:
  - Usage-based tiers: Hot $0.06/GB-mo (accessed in the last 7 days), Warm $0.03 (7–30 days), Cold $0.015.
  - Egress, ingress, request and IOPS fees are all zero, including cross-region and cross-cloud.
  - CoreWeave claims up to 7 GB/s per GPU.
  - Sources: [CoreWeave storage pricing docs](https://docs.coreweave.com/docs/pricing/pricing-storage); [CoreWeave blog: expanding AI Object Storage](https://www.coreweave.com/blog/expanding-coreweave-ai-object-storage-unified-dataset-lower-costs-and-unmatched-scale)
- CoreWeave's LOTA (Local Object Transport Accelerator) is a proxy/cache on every GPU node in CKS. Blocks & Files reported that LOTA was due to extend to other clouds and on-prem in "early 2026", and I did not confirm that it shipped — [Blocks & Files Oct 2025](https://www.blocksandfiles.com/ai-ml/2025/10/16/coreweaves-lota-tech-moves-object-data-at-high-speed/1597613); [CoreWeave press Oct 16 2025](https://investors.coreweave.com/news/news-details/2025/CoreWeave-Unveils-AI-Object-Storage-Redefining-How-AI-Workloads--Access-and-Scale-Data-2025-134hIiFR9N/default.aspx)
- CoreWeave's "Zero Egress Migration" (0EM) pays the egress fees for a customer's initial move off third-party clouds — [CoreWeave news](https://coreweave.com/news/coreweave-announces-zero-egress-migration-unlocking-multi-cloud-development-for-ai-workloads)
- CoreWeave says the usage-based billing tiers cut storage costs by more than 75% for typical AI workloads. This is a vendor claim — [CoreWeave blog](https://wf.coreweave.com/blog/slash-storage-costs-up-to-75-with-automated-usage-based-billing-levels)
- RunPod network volumes:
  - Standard: $0.07/GB-mo for the first 1 TB, $0.05/GB-mo beyond that.
  - High-performance tier: about $0.14/GB-mo.
  - No ingress or egress fees on pods.
  - Volumes are tied to a single datacenter.
  - Sources: [RunPod pricing docs](https://docs.runpod.io/pods/pricing.md); [RunPod network volumes](https://docs.runpod.io/storage/network-volumes)
- Nebius:
  - Shared filesystem $0.08/GiB-mo; non-replicated block storage $0.053/GiB-mo.
  - Network ingress and egress are free.
  - Object storage egress is a separate line item, listed at $0.015/GiB for Standard.
  - Source: [Nebius prices](https://nebius.com/prices)
- Nebius's documentation for Mountpoint-s3 says the default throughput cap is 1.25 GB/s (10 Gbps) unless raised — [Nebius docs](https://docs.nebius.com/object-storage/interfaces/mountpoint-s3)
- Lambda: a third-party source says Lambda, RunPod, Voltage Park and Salad charge no outbound transfer. I did not verify this on Lambda's own pricing page — [gpuperhour.com](https://gpuperhour.com/reference/data-egress)

### Inferences
- Hyperscaler egress is the main tax on "data follows the GPUs". Neoclouds have made zero egress the norm, but they also make data sticky: each one has its own regional volumes and object stores, and free egress out of a neocloud does not remove the hyperscaler-side fee.
- Neocloud "hot" storage ($0.06–0.08/GB-mo) costs 3–4x R2 or Tigris Standard ($0.015–0.02). Teams are therefore pushed to keep a cheap canonical copy elsewhere and stage hot data near GPUs, which creates the need for a caching or sync layer.
- At 100 TB, holding data on CoreWeave Hot costs about $6k/mo versus about $1.5k/mo on R2 (arithmetic from the prices above).

### Gaps
- No primary-page confirmation for Lambda, Together AI, Crusoe or Vast.ai storage prices, limits or egress. Vast.ai is a marketplace, and egress there likely varies by host (unverified).
- Hyperscaler figures come from aggregators. I did not check whether AWS, GCP or Azure changed list egress in 2025–26. The free-egress-on-exit programs prompted by the EU Data Act exist (from older knowledge) but only cover leaving a provider for good.
- I did not get Together AI or Crusoe managed-storage documentation.

## Q2. Data-loading bottlenecks: GPU idle on I/O, checkpoint write/restore, model-weight cold start

### Takeaway
Peer-reviewed and practitioner evidence shows I/O and preprocessing stalls can leave GPUs idle for large fractions of training. The most-cited peer-reviewed figure is up to 75% of time on HDD-backed setups. MLPerf Storage v2.0 (2025) made checkpointing a first-class benchmark. Weight cold start for 100–200 GB models is now tens of seconds with streaming loaders, versus minutes when weights are downloaded to disk first.

### Cited Findings
**GPU idle time**
- In "Analyzing and Mitigating Data Stalls in DNN Training" (VLDB 2021, older), fetch stalls left GPUs idle up to 75% of training time in one HDD configuration. The paper also found frameworks use CPU and memory inefficiently even with DALI — [arXiv 2007.06775](https://arxiv.org/pdf/2007.06775.pdf)
- Uber reported GPU utilization of 10–15% while its data pipeline was the bottleneck, raised to over 60% after optimization. This is an older case study — [Uber engineering](https://www.uber.com/au/en/blog/accelerating-deep-learning/)
- A December 2025 arXiv preprint states GPU utilization often falls below 50% in training, citing earlier work. The figure is illustrative — [arXiv 2512.06699](https://arxiv.org/pdf/2512.06699v1)
- Backblaze says an unnamed team spent "roughly two-thirds" of GPU time waiting on data. This is vendor marketing — [Backblaze blog](https://www.backblaze.com/blog/why-your-gpu-is-sitting-idle-the-data-pipeline-problem-no-one-talks-about/)

**MLPerf Storage v2.0 (Aug 2025)**
- The round had more than 200 results from 26 organizations and added checkpointing tests. Submitted systems supported about 2x the accelerators of v1.0 — [HPCwire](https://www.hpcwire.com/aiwire/2025/08/05/mlperf-storage-v2-0-results-highlight-storages-role-in-ai-training-at-scale/)
- Pass thresholds: 90% accelerator utilization for 3D U-Net and ResNet-50, 70% for CosmoFlow — [JuiceFS MLPerf page](https://juicefs.com/docs/cloud/benchmark/mlperf_storage)
- MLCommons describes a synchronous checkpoint scenario of 15 TB written in under 5 s, about 3.6 TB/s cluster-wide — [MLCommons](https://mlcommons.org/?p=3058)
- Vendor-reported results:
  - Alluxio: 99.57% utilization on ResNet-50 with 128 accelerators; Llama3-8B checkpoint at 4.29 GiB/s read and 4.54 GiB/s write — [Alluxio](https://www.alluxio.io/blog/alluxio-demonstrates-strong-performance-in-mlperf-storage-v2-0-benchmarks)
  - JuiceFS: 92.7% on 3D U-Net — [JuiceFS](https://juicefs.com/docs/cloud/benchmark/mlperf_storage)
  - Hammerspace: above 94.7% average — [Futurum](https://futurumgroup.com/?p=80148)

**Weight cold start**
- AWS EKS: for a 200 GB model, s5cmd takes about 25 s from S3 to NVMe and Run:ai Model Streamer about 20 s to GPU, about 45 s in total. Below about 100 GiB, torch.compile, not weight loading, dominates startup — [AWS Containers blog](https://aws.amazon.com/blogs/containers/fast-model-loading-for-ai-inference-on-amazon-eks)
- Google says Run:ai Model Streamer on GKE with GCS loads weights up to 6x faster than conventional methods. This is a vendor claim — [Google Cloud blog](https://cloud.google.com/blog/products/containers-kubernetes/nvidia-runai-model-streamer-supports-cloud-storage)
- NVIDIA describes Model Streamer as streaming weights from storage directly into GPU memory. CoreWeave Tensorizer streams tensor by tensor but requires converting from safetensors — [NVIDIA dev blog](https://developer.nvidia.com/blog/reducing-cold-start-latency-for-llm-inference-with-nvidia-runai-model-streamer); [CoreWeave Tensorizer](https://coreweave.com/blog/coreweaves-tensorizer-decrease-pytorch-model-load-times)
- Azure reported that streaming from Blob lets replicas serve "in seconds rather than minutes" (May 2026) — [Azure SDK devblog](https://devblogs.microsoft.com/azure-sdk/?p=3825)
- NVIDIA Dynamo has a documented "fast model loading" path, which signals that the inference stack now treats loading as a core concern — [NVIDIA Dynamo docs](https://docs.nvidia.com/dynamo/kubernetes/model-deployment/model-loading/fast-model-loading)

### Inferences
- Cold-start time depends on where the weights sit. The 45 s figure assumes same-region S3 at high bandwidth. Pulling 200 GB across clouds or the internet, for example at 1.25 GB/s default caps, would take minutes or more and incur egress. A cross-cloud weight cache or registry close to each neocloud is therefore valuable.
- Checkpoint bandwidth at frontier scale (TB/s) is served by parallel file systems such as VAST, Weka, DDN and Lustre. Small labs on object storage depend on async or sharded checkpointing.

### Gaps
- I found no 2025–26 public posts from Meta, OpenAI or Anthropic with quantified I/O idle time or checkpoint restore times in this pass. Meta's Llama 3 paper (2024) discusses checkpointing and interruptions (older; not re-verified here).
- I found no independent measurement of checkpoint *restore* time after a failure on neocloud object storage.
- The specific JuiceFS 75% small-file result's workload heading was ambiguous; check the official MLCommons tables.

## Q3. Solutions landscape: what each solves and misses, and pricing models

### Takeaway
The stack splits into five layers:
- (a) Cheap or global object stores: R2, Tigris, B2, Wasabi, neocloud object storage.
- (b) Caching and FUSE layers: Alluxio, JuiceFS, Mountpoint, GCS FUSE, LOTA, SkyPilot MOUNT_CACHED.
- (c) High-performance parallel file systems: VAST, Weka NeuralMesh, DDN, Lustre/FSx, Hammerspace.
- (d) Data formats and versioning: Xet, Lance, lakeFS, DVC, Delta/Iceberg.
- (e) Orchestrator mounts: SkyPilot, Modal.

Nothing owns the cross-cloud problem end to end: one namespace, cached near any neocloud, without egress shocks, priced for 10 TB–1 PB. Tigris, which Dropbox plans to acquire, is the closest pure play, and CoreWeave LOTA is the closest neocloud-native one.

### Cited Findings
**Object stores and caches**
- Tigris describes itself as a "globally distributed storage service purpose-built for AI" and S3-compatible, with good handling of small files such as embeddings. Sites at Series A (Oct 2025): Virginia, Chicago and San Jose, expanding to London, Frankfurt and Singapore — [TechCrunch Oct 2025](https://techcrunch.com/2025/10/09/this-distributed-data-storage-startup-wants-to-take-on-big-cloud/); [Tigris blog Series A](https://www.tigrisdata.com/blog/series-a/)
- Tigris says existing customers keep the same product, pricing and support while the Dropbox deal is pending — [ITPro](https://www.itpro.com/business/acquisition/dropbox-targets-ai-infrastructure-gains-with-usd350m-tigris-data-acquisition); [The New Stack](https://thenewstack.io/dropbox-acquires-tigris-s3-alternative/?p=22842355)
- CoreWeave LOTA: a node-local proxy and cache that accelerates object reads on CoreWeave GPU nodes. Cross-cloud support was promised (see Q1) — [Blocks & Files](https://www.blocksandfiles.com/ai-ml/2025/10/16/coreweaves-lota-tech-moves-object-data-at-high-speed/1597613)
- Mountpoint for S3: open source, so cost is just S3 storage and requests. AWS measured about 4.85 GB/s per node on c6i.16xlarge and recommends caching for multi-epoch training — [AWS HPC blog](https://aws.amazon.com/blogs/hpc/improve-the-speed-and-cost-of-hpc-deployment-with-mountpoint-for-amazon-s3); [AWS ML blog Dec 2025](https://aws.amazon.com/blogs/machine-learning/applying-data-loading-best-practices-for-ml-training-with-amazon-s3-clients)
- GCS FUSE file cache serves repeat reads from local SSD bundled with GPU VMs at no extra storage charge. Google recommends it for multi-epoch training — [GCS FUSE file cache docs](https://docs.cloud.google.com/storage/docs/gcsfuse-file-cache); [GCS FUSE AI/ML architecture](https://docs.cloud.google.com/architecture/optimize-ai-ml-workloads-cloud-storage-fuse)
- FSx for Lustre:
  - Billed per GB-month plus throughput per MBps-month.
  - AWS examples use about $0.14–0.145/GB-mo SSD and $0.52/MBps-mo.
  - The newer Intelligent-Tiering class starts under $0.005/GB-mo for cold tiers.
  - EFA and GPUDirect Storage support, up to 1,200 Gbps per client.
  - Sources: [FSx for Lustre pricing](https://aws.amazon.com/fsx/lustre/pricing); [AWS News: new Lustre storage class](https://aws.amazon.com/blogs/aws/amazon-fsx-for-lustre-adds-new-storage-class-with-the-lowest-cost-and-only-fully-elastic-lustre-file-storage)
- Alluxio and JuiceFS: both are caching or distributed-FS layers over object storage that pass the MLPerf Storage utilization thresholds (see Q2) — [Alluxio](https://www.alluxio.io/blog/alluxio-demonstrates-strong-performance-in-mlperf-storage-v2-0-benchmarks); [JuiceFS](https://juicefs.com/docs/cloud/benchmark/mlperf_storage)

**Orchestrator mounts (SkyPilot)**
- SkyPilot Storage offers MOUNT, COPY and MOUNT_CACHED modes:
  - MOUNT_CACHED uses rclone VFS with async write-back.
  - It is only eventually consistent across multiple nodes.
  - SkyPilot flushes uploads before marking a task done.
  - The cache size is tunable (example vfs_cache_max_size: 100G).
  - Sources: [SkyPilot storage docs](https://docs.skypilot.co/en/latest/reference/storage.html) (search snippet; page fetch blocked); [SkyPilot blog: cache tuning](https://blog.skypilot.co/cache-tuning/); [SkyPilot blog: high-performance checkpointing](https://blog.skypilot.co/high-performance-checkpointing/)
- VAST Data publishes a SkyPilot-on-Kubernetes integration. The cached mount keeps reads on local disk, 10 GB by default — [VAST KB](https://kb.vastdata.com/docs/setting-up-skypilot-with-kubernetes-and-vast-data); [VAST blog](https://www.vastdata.com/blog/instant-data-access-for-skypilot-ai-workloads)

**Formats and versioning (Hugging Face Xet)**
- Xet replaces Git LFS with chunk-level, global content-defined deduplication: chunks are hashed and grouped into 64 MB blocks.
- It became the default for new HF users and orgs in May 2025, and "well over a dozen PBs" were migrated via a Git LFS bridge.
- HF estimated that about 200 TB of PyTorch checkpoints at 50% dedup would save up to 100 TB.
- Sources: [HF blog: migrating the Hub to Xet](https://huggingface.co/blog/migrating-the-hub-to-xet); [HF Xet dedup docs](https://huggingface.co/docs/hub/xet/deduplication); [HF blog: from files to chunks](https://huggingface.co/blog/from-files-to-chunks)
- JFrog Artifactory added native Xet protocol support, and an IETF draft for Xet exists (draft-denis-xet-01, Dec 2025). Xet is becoming a de facto model-artifact transfer protocol — [JFrog](https://jfrog.com/blog/native-xet-support-in-jfrog-artifactory); [IETF draft](https://datatracker.ietf.org/doc/html/draft-denis-xet-01)
- HF also added Parquet content-defined chunking so dataset edits dedupe — [HF Parquet CDC](https://huggingface.co/blog/parquet-cdc)

**Formats and versioning (LanceDB / Lance)**
- LanceDB markets a "Multimodal Lakehouse" on the open Lance columnar format, launched alongside its Series A in June 2025 — [LanceDB Series A blog](https://lancedb.com/blog/series-a-funding)

**Parallel file systems**
- WEKA rebranded its platform as NeuralMesh (2025) and launched it on Oracle Cloud Infrastructure (June 2026, per an aggregator) — [yespress WEKA profile](https://yespress.io/weka)
- DDN is pushing Infinia, a multi-protocol object/data platform — [Blocks & Files Mar 2025](https://blocksandfiles.com/2025/03/04/storage-ai-acquisitions/)

### Inferences
What each layer solves and misses:
- Object stores (R2/Tigris/B2) solve cost and egress but not per-GPU throughput or POSIX semantics. They need a cache or streamer next to the GPUs.
- Caches and FUSE (Alluxio, JuiceFS, Mountpoint, GCS FUSE, MOUNT_CACHED) solve repeat-read throughput, but they are per-cluster. Cold misses across clouds still pay egress and WAN latency, and consistency is weak across multiple writers.
- Parallel file systems (VAST, Weka, DDN, Lustre) solve TB/s checkpoint bandwidth but are priced for large deployments, usually bundled into neocloud contracts, and they do not span clouds.
- Xet and Lance cut bytes moved through dedup and columnar random access, but they are formats and protocols, not placement or caching services.
- Orchestrators (SkyPilot, Modal) hide the plumbing, but SkyPilot delegates to whatever bucket and rclone cache you use, and Modal Volumes are Modal-only.

### Gaps
- I did not retrieve current pricing for Alluxio, JuiceFS Enterprise or Cloud, Weka, VAST, DDN, lakeFS Cloud, DVC Studio or Modal Volumes. Modal Volumes v2 limits returned no relevant search results.
- I did not research Delta or Iceberg for ML specifically, or lakeFS/DVC 2025–26 developments, within the tool budget.
- GCS FUSE "Rapid Cache >2 TB/s" appeared in a search summary without a verifiable primary source, so I excluded it.

## Q4. Market signals: funding, valuations, acquisitions 2024–2026, market size

### Takeaway
Capital is concentrating at the top. VAST Data reached $30B in April 2026 with more than $500M committed ARR. Pure-play data mobility is consolidating: Dropbox agreed to buy Tigris for about $350M in cash in November 2026, about a year after Tigris's $25M Series A. AI-native data formats are raising growth rounds (LanceDB $57.5M Series B, Nov 2026). Market-size estimates for "AI-powered storage" vary by more than 6x across research firms, so they are weak evidence.

### Cited Findings
**VAST Data**
- $1B Series F at a $30B valuation, announced April 22, 2026. Drive Capital and Access Industries co-led, with Nvidia, Fidelity and NEA participating.
- The round was primary plus secondary; one report says more than half went to secondaries.
- Prior valuation was $9.1B (Series E, late 2023).
- The company reports more than $4B in cumulative bookings and more than $500M committed ARR at FY2026 end, and is reportedly considering an IPO.
- Sources: [VAST press release](https://www.vastdata.com/press-releases/vast-series-f-financing-at-30-billion-valuation); [Bloomberg](https://www.bloomberg.com/news/articles/2026-04-22/nvidia-backed-vast-data-raises-1-billion-triples-valuation-to-30-billion); [SiliconANGLE](https://siliconangle.com/2026/04/22/vast-data-raises-1b-30b-valuation-ai-infrastructure-demand-accelerates/); [Bloomberg Law IPO](https://news.bloomberglaw.com/private-equity/nvidia-backed-vast-data-triples-value-to-30-billion-mulls-ipo)
- Conflict: CB Insights lists a $500M Series F dated March 10, 2026 — [CB Insights](https://www.cbinsights.com/company/vast-data/financials)

**Tigris Data**
- Dropbox signed a definitive agreement on November 3, 2026, announced November 5, to acquire all equity for about $350M in cash, subject to adjustments. It is likely Dropbox's largest acquisition to date.
- Dropbox also unveiled "DBX Agent Cloud", initially standalone object storage. There is no GA date, and the deal had not closed as of reports.
- Sources: [Dropbox 8-K, SEC](https://www.sec.gov/Archives/edgar/data/0001467623/000146762326000056/dbx-20261103.htm); [ITPro](https://www.itpro.com/business/acquisition/dropbox-targets-ai-infrastructure-gains-with-usd350m-tigris-data-acquisition); [HPCwire/BigDataWire](https://www.hpcwire.com/bigdatawire/this-just-in/dropbox-plans-to-acquire-tigris-data-unveils-dbx-agent-cloud/)
- Tigris was founded in 2022 by ex-Uber storage engineers (CEO Ovais Tariq).
- $25M Series A, Oct 9, 2025, led by Spark Capital with a16z (and Basis Set reportedly). Dealroom lists a $100M valuation, which I could not confirm elsewhere. Total raised was about $25.1M per CB Insights.
- Sources: [TechCrunch](https://techcrunch.com/2025/10/09/this-distributed-data-storage-startup-wants-to-take-on-big-cloud/); [SiliconANGLE](https://siliconangle.com/2025/10/09/tigris-data-raises-25m-ai-optimized-cloud-storage-service/); [Dealroom](https://dealroom.co/companies/tigris-data/); [CB Insights](https://www.cbinsights.com/company/tigris-1/financials)

**WEKA**
- Last priced round: $140M Series E at $1.6B post-money (May 2024, older), led by Valor with Nvidia participating. About $40M of it was secondary.
- I found no 2025–26 round.
- Sources: [WEKA press](https://www.weka.io/news/weka-nets-140m-in-series-e-funding-at-1-6b-valuation); [TechCrunch 2024](https://techcrunch.com/2024/05/15/weka-raises-140m-as-the-ai-boom-bolsters-data-platforms)

**LanceDB**
- $30M Series A (June 24, 2025) led by Theory Ventures, with CRV, YC, Databricks Ventures and others — [LanceDB blog](https://lancedb.com/blog/series-a-funding)
- $57.5M Series B (Nov 17, 2026) led by Bessemer and Innovation Endeavors, bringing the total to about $98.5M. Reported via a search summary, and one source notes Microsoft AI as a customer — [SiliconANGLE](https://siliconangle.com/?p=854396); [FourWeekMBA](https://fourweekmba.com/ai-lancedb-raises-57-5m-1-9x-its-a-microsoft-ai-a-customer/)

**Others**
- Hammerspace: $100M at more than $500M valuation (Apr 2025), led by Altimeter and ARK. Analysts see it as an acquisition target — [TechCrunch](https://techcrunch.com/2025/04/16/hammerspace-an-unstructured-data-wrangler-used-by-nvidia-meta-and-tesla-raises-100m-at-500m-valuation); [TechTarget](https://www.techtarget.com/searchstorage/news/366622858/Hammerspace-vacuums-100-million-in-Series-B-to-gear-for-IPO)
- DDN took $300M in private equity funding, reported Mar 2025 as recent; it was Blackstone, per earlier reports I did not re-verify — [Blocks & Files](https://blocksandfiles.com/2025/03/04/storage-ai-acquisitions/)
- Blocks & Files (Mar 2025) noted no major storage acquisitions by incumbents (Dell, HPE, NetApp, Pure) and called one "overdue" — [Blocks & Files](https://www.blocksandfiles.com/ai-ml/2025/03/04/storage-challengers-threaten-incumbents-as-acquisition-pressure-mounts/1607243)

**Market size**
- "AI-powered storage" 2025 estimates:
  - About $6.15B (TechSci)
  - $20.4B (MRFR)
  - $27.06B (Research and Markets; $76.6B by 2030)
  - $35.9B (Fortune BI)
  - $39.5B (TBRC)
  - Sources: [TechSci](https://www.techsciresearch.com/report/ai-powered-storage-market/20810.html); [MRFR](https://www.marketresearchfuture.com/reports/ai-powered-storage-market-8703); [Research and Markets](https://www.researchandmarkets.com/reports/6260388/ai-powered-storage-market-share-analysis); [Persistence MR](https://www.persistencemarketresearch.com/market-research/ai-powered-storage-market.asp)

### Inferences
- VAST's committed ARR above $500M is a more credible bottom-up signal than the analyst TAMs.
- The Tigris exit (about $350M on about $25M raised) shows strategic acquirers value the global, zero-egress object-store position. It also takes the leading independent "data follows GPUs" startup off the neutral market, which may open room for new entrants.
- Neoclouds (CoreWeave AI Object Storage, Nebius) are verticalizing storage to capture data gravity, which works against cross-cloud neutrality.

### Gaps
- Alluxio, JuiceFS (Juicedata), lakeFS (Treeverse), Iterative/DVC and Modal funding were not retrieved.
- CoreWeave's storage revenue is not broken out in the sources I saw.
- No credible TAM exists specifically for "cross-cloud AI data mobility".
- WEKA 2025–26 financing: none found, which may mean none occurred or a search miss.

## Q5. Who is underserved (small labs and startups with 10 TB–1 PB; multi-cloud GPU users)?

### Takeaway
The underserved segment is teams of roughly 10 TB–1 PB that rent GPUs opportunistically across several neoclouds and marketplaces. Neocloud storage is regional and sticky, parallel file systems are priced for large contracts, hyperscaler egress penalizes their canonical copies, and DIY caching (rclone, Mountpoint, JuiceFS) puts the ops burden on small teams. Most of this is my inference from the cost and product structure above, not from direct surveys.

### Cited Findings
- RunPod network volumes are tied to one datacenter, so moving GPUs across regions means re-staging data — [RunPod network volumes](https://docs.runpod.io/storage/network-volumes); [RunPod blog](https://www.runpod.io/blog/network-volumes-on-runpod-what-they-are-and-when-you-need-one)
- SkyPilot MOUNT_CACHED is only eventually consistent across nodes, and default caches are small (10 GB in VAST's integration example). DIY tuning is required — [VAST KB](https://kb.vastdata.com/docs/setting-up-skypilot-with-kubernetes-and-vast-data); [SkyPilot cache tuning blog](https://blog.skypilot.co/cache-tuning/)
- CoreWeave's zero egress and LOTA apply within CoreWeave, and cross-cloud LOTA was only "promised" for 2026 — [Blocks & Files](https://www.blocksandfiles.com/ai-ml/2025/10/16/coreweaves-lota-tech-moves-object-data-at-high-speed/1597613)
- Nebius object-storage defaults (1.25 GB/s Mountpoint cap) mean a multi-hundred-GB weight or shard pull is bandwidth-bound unless tuned — [Nebius docs](https://docs.nebius.com/object-storage/interfaces/mountpoint-s3)
- Tigris's pitch targets developers moving away from "Big Cloud", and its pending Dropbox ownership adds roadmap uncertainty for small customers, although Tigris says product and pricing are unchanged during the transaction — [TechCrunch](https://techcrunch.com/2025/10/09/this-distributed-data-storage-startup-wants-to-take-on-big-cloud/); [ITPro](https://www.itpro.com/business/acquisition/dropbox-targets-ai-infrastructure-gains-with-usd350m-tigris-data-acquisition)

### Inferences
Back-of-envelope costs for a 100 TB dataset, from the prices above:
- Storage: about $1.5k/mo on R2, $2k/mo on Tigris, $6k/mo on CoreWeave Hot, about $8k/mo on Nebius shared FS.
- Moving it out of AWS once costs about $5k–9k in egress, so egress hurts mainly when canonical data sits in a hyperscaler.

Open opportunities:
- A neutral, globally cached data plane with POSIX/streaming access near each neocloud region, zero egress, and Xet or Lance-style dedup and random access.
- Integrated checkpoint and weight distribution across clouds: async checkpoints to a cheap global store with fast restore anywhere, and a weight registry with streaming into GPU memory.
- Pricing per TB-month without minimum contracts, which VAST, Weka and DDN do not appear to offer to small teams (unverified; their pricing is not public).

The Dropbox–Tigris deal and LanceDB's Series B suggest investors and acquirers see this layer as strategic, but neither product fully covers multi-neocloud caching.

### Gaps
- I found no survey or quantitative data on how many small labs train across multiple GPU clouds, or what share of their spend goes to data movement.
- HN and community discussions were not reviewed within the tool budget.
- I did not check Vast.ai's and Together AI's storage specifics.
