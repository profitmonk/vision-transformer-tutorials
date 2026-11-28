# How Physical-AI Teams Manage and Move Training Data, and What Hurts (as of Nov 2026)

Method note: research ran on 2026-11-28. Direct fetches of huggingface.co, arxiv.org, foxglove.dev and blocksandfiles.com were **blocked by the session network policy (DNS failure)**, so claims from those sites come from search-engine snippets and summaries, not full-page reads. Treat those claims as moderately reliable and check them against the primary pages before quoting. github.com could be fetched. The searches turned up no Reddit or Hacker News threads, so the practitioner complaints come mostly from GitHub issues, vendor blogs and papers.

## 1. Dataset sizes and growth

### Takeaway
Public robot-manipulation corpora are still measured in thousands of hours and hundreds of GB to low TB. Examples: OXE at roughly 1.4M trajectories and more than 400 GB, DROID at about 76k trajectories and 350 hours, and AgiBot World at more than 1M trajectories and about 8k video hours. Proprietary VLA corpora are about 10k+ hours (Physical Intelligence). World-model and AV corpora are 1–3 orders of magnitude larger: NVIDIA Cosmos reports 20M hours of video, and its curation tooling is pitched at more than 100 PB. Raw per-robot capture can reach TBs per day, which is why most teams reduce data at the edge.

### Cited Findings
- **DROID**: about 76k demonstration trajectories, roughly 350 hours, 564 scenes, 86 tasks, 52 buildings, collected over 12 months. A later benchmark table lists about 92k trajectories, about 414 video hours and about 138 action hours. — [DROID paper (arXiv 2403.12945)](https://arxiv.org/html/2403.12945); [RoboJEPA comparison table, arXiv 2610.10515 (2026)](https://arxiv.org/pdf/2610.10515)
- **AgiBot World**: more than 1M trajectories from 100 real robots. A 2026 comparison table lists the dual-arm subset at about 160k trajectories, 7,951 video hours and 2,649 action hours. The authors say that a fraction of their data, "1/10 of the data volume in hours compared to OXE", still improved generalizability by 18%. — [AgiBot World Colosseo, arXiv 2503.06669](https://arxiv.org/html/2503.06669v4); [arXiv 2610.10515](https://arxiv.org/pdf/2610.10515)
- **Open X-Embodiment**: about 1.4M trajectories. A talk summary from Physical Intelligence puts it at roughly 3,800 hours, "mostly static lab scenes". The LeRobot v0.4.0 release describes OXE-level as "> 400GB". — [arXiv 2610.10515 table](https://arxiv.org/pdf/2610.10515); [AI Engineer talk "Robotics: why now"](https://ai.engineer/talks/cGLa8DsOYdk-robotics-why-now); [LeRobot v0.4.0 blog](https://huggingface.co/blog/lerobot-release-v040)
- **DROID metadata alone** in LeRobot v3: the `meta/episodes/` folder is about 592 MB across 7 Parquet files, from per-episode stats for about 96k episodes. This is a third-party estimate. — [iotdigitaltwinplm.com (2026)](https://iotdigitaltwinplm.com/lerobot-dataset-v3-chunked-parquet-streaming-robot-data-2026/)
- **Physical Intelligence π0**: about 10,000 hours of proprietary robot data across 7 robots and 68 tasks, plus OXE. The openpi README says "10k+ hours". The figure is company-reported and has not been independently audited. — [The Batch](https://www.deeplearning.ai/the-batch/p0-a-machine-learning-system-for-household-robotics); [openpi GitHub](https://github.com/Physical-Intelligence/openpi)
- **NVIDIA Cosmos**: trained on "9,000 trillion tokens from 20 million hours" of real-world environmental, industrial, robotics and driving data. A different NVIDIA post cites "18 quadrillion tokens" and "2 million hours", a conflict that remains unresolved. NVIDIA says 20M hours can be curated "in two weeks on Blackwell vs 3.4 years on unoptimized CPU pipelines", and that NeMo Curator handles "over 100 petabytes". — [NVIDIA blog](https://blogs.nvidia.com/blog/cosmos-world-foundation-models); [NVIDIA developer blog](https://developer.nvidia.com/blog/advancing-physical-ai-with-nvidia-cosmos-world-foundation-model-platform)
- **GR00T**: trained on real, synthetic (GR00T-Mimic and GR00T-Dreams) and internet video. NVIDIA gives no hour count. — [NVIDIA blog](https://blogs.nvidia.com/blog/robot-learning-humanoid-development)
- **Scale AI**: says "1000+ hours of diverse demonstration data are collected and uploaded to its platform daily", that it can ingest petabyte-scale data, and that it had completed more than 100k production hours by its Sept 2025 update. Named customers include Physical Intelligence and Generalist AI. — [Scale robotics page](https://scale.com/robotics); [Scale blog "Expanding Our Data Engine for Physical AI"](https://scale.com/blog/physical-ai)
- **Per-robot volume estimates** (illustrative and assumption-heavy):
  - The 2026 "Robot Data Factory" paper models always-on recording at about 3.32 TB per robot per day. — [arXiv 2609.16705](https://arxiv.org/html/2609.16705v1)
  - A mobile robot with 4 cameras, depth and lidar produces 40–80 GB per operating hour with H.264. A 50-robot fleet on two shifts would produce "tens of TB/day" if everything were uploaded (vendor blog). — [Merklebot](https://merklebot.com/blog/hybrid-cloud-storage-for-robotics.html)
  - Joint logs at 200 Hz plus depth cameras at 90 FPS can reach "many terabytes per day" for one robot (vendor blog). — [Trossen Robotics](https://www.trossenrobotics.com/post/robotic-data-pipeline-sensor-streams-to-training-datasets)
- **AV scale**: no reliable company-confirmed storage figures turned up.
  - Waymo reports 200M+ fully autonomous miles and a "quantitative data engine". — [Waymo blog, Aug 2026](https://waymo.com/blog/2026/08/10ailessons/)
  - Tesla's storage is undisclosed. Third-party estimates such as "~1.5 PB per training cycle" and "25 TB/vehicle/day" for Waymo come from low-quality blogs and should not be cited as fact. — [introl.com](https://introl.com/blog/autonomous-vehicle-ai-infrastructure-edge-cloud-gpu-requirements); [IEEE Spectrum (older)](https://spectrum.ieee.org/tesla-autopilot-data-deluge)
  - The widely cited "4 TB/day per AV" is an informal Intel estimate from around 2016–2019 and is old.
- **Zoox** uses Quobyte storage for robotaxi training. Only the headline was seen; the article was blocked. — [Blocks & Files, Jul 2025](https://www.blocksandfiles.com/ai-ml/2025/07/01/quobyte-storage-powers-zoox-robotaxi-training/1607122)

### Inferences
- Size jumps from roughly 0.4–few TB (public VLA sets) to tens or hundreds of PB (video world models, AV fleets). The "data must follow GPUs" problem is mild for academic VLA fine-tuning but severe for world-model and AV pretraining, and for companies running teleop fleets at 1000+ hours per day.
- Hours are growing roughly 10x every 1–2 years: OXE at about 3.8k hours (2023), AgiBot at about 8k hours (2025), π0 at 10k+ hours (2024), and Scale at 1000+ hours per day (2025–26). Venture funding in data-collection companies supports this trend: GenRobot $100M (Nov 2026), Mecka $60M Series B (Oct 2026), Ropedia $30M (Jul 2026), Generalist $400M (Jun 2026). — [TechNode](https://technode.com/2026/11/02/robot-training-data-startup-genrobot-ai-raises-100-million-in-series-a-funding/); [Unite.ai](https://www.unite.ai/mecka-raises-60m-series-b-to-scale-robot-data-and-deployment/); [Tech Startups](https://techstartups.com/2026/07/23/ropedia-raises-30m-to-build-the-data-infrastructure-powering-physical-ai-and-robotics/); [Robotics & Automation News](https://roboticsandautomationnews.com/2026/06/05/generalist-ai-raises-400-million-to-scale-robot-intelligence-platform/102307/)

### Gaps
- No TB figures were found for DROID raw (RLDS) or AgiBot World. Commonly cited numbers (e.g., DROID RLDS ~1.7 TB) could not be verified because arxiv.org and huggingface.co were blocked.
- No verified per-robot-per-day teleop volume from a real company (PI, Tesla Optimus, Figure, 1X) turned up, only models and estimates.
- No confirmed Tesla or Waymo storage figures.

## 2. Formats and tooling, and how teams curate and search episodes

### Takeaway
The open ecosystem is converging on three layers:
- **Recording**: ROS bags / MCAP on the robot.
- **Training**: LeRobotDataset v3 (Parquet plus MP4/AV1 video, chunked into large shared files with episode offsets, streamable from the Hub or buckets), with Lance as an emerging alternative. Older options are RLDS/TFDS (OXE, DROID), HDF5 and Zarr.
- **Inspection and curation**: Foxglove and Rerun for visualization and indexing; Voxel51, Encord and Applied Intuition for search and curation by content and embeddings.

### Cited Findings
- **LeRobotDataset v3.0** was merged in Sept 2025 and introduced:
  - "chunked episodes for massive scale (OXE-level)", efficient video storage and streaming, and unified Parquet metadata ("no more scattered JSONs"). — [LeRobot on X](https://x.com/LeRobotHF/status/1967985390117343737)
  - Fewer, larger files to reduce file-system pressure and speed initialization. Each episode is a slice of shared files located by offsets. — [LeRobot v3 docs](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
  - `StreamingLeRobotDataset` streams from the Hub with on-the-fly video decoding. `--dataset.streaming=true` and `--dataset.repo_type=bucket` stream from a bucket. — [LeRobot v3 docs](https://huggingface.co/docs/lerobot/main/en/lerobot-dataset-v3)
  - Porting DROID to v3 is "slow to process and needs substantial local storage". — [Porting datasets v3 docs](https://huggingface.co/docs/lerobot/porting_datasets_v3)
  - One guide attributes the shift partly to inode limits. — [phospho docs](https://docs.phospho.ai/learn/lerobot-dataset)
- **Lance**: LeRobot reads Lance datasets natively since lerobot#4363, and a sample dataset is `lance-format/lerobot-pusht-lance`. PushT ships without a vector index. — [LanceDB docs](https://docs.lancedb.com/training/lerobot); [LanceDB LeRobotDataset integration](https://docs.lancedb.com/integrations/lerobotdataset)
- **Rerun**:
  - Reads LeRobot v2.1 and v3. Querying on a catalog server requires converting each episode to its own `.rrd` file.
  - The OSS Rerun server can query recordings, align multi-rate sensors to a common timeline, and export to LeRobot format (`rerun-lerobot` package).
  - Semantic frame search runs through external stores like LanceDB. — [Rerun LeRobot docs](https://rerun.io/docs/howto/logging-and-ingestion/lerobot); [Rerun export guide](https://rerun.io/docs/howto/query-and-transform/lerobot_export)
  - A Voxel51 competitive page says Rerun's segment embeddings for MCAP are beta, with no built-in vector search. This claim comes from a competitor. — [Voxel51 vs Rerun](https://voxel51.com/compare/voxel51-vs-rerun)
- **Recording formats**: rosbag2, MCAP and HDF5 dominate. MCAP is "worth the extra setup if you expect to scale past a few thousand episodes". Recommended practice is rosbag2 in MCAP format with hardware timestamps, because software timestamps have 5–20 ms jitter. — [Claru teleop rig guide (2026)](https://claru.ai/guides/how-to-setup-a-teleoperation-rig)
- **Conversion pain**: topics arrive at different rates and with jitter, joints are published in varying order, and the LeRobot loader rejects unevenly spaced frames. Hence many single-purpose converters such as rosbag-to-lerobot and phys-ai-dataconverter. — [rosbag-to-lerobot GitHub](https://github.com/alej96/rosbag-to-lerobot); [phys-ai-dataconverter PyPI](https://pypi.org/project/phys-ai-dataconverter/)
- **Foxglove**:
  - Foxglove Agent runs on-robot, indexes logs at the edge, and lets users selectively import time ranges to the cloud.
  - Free tier: 10 GB storage and 5 devices. Pro adds edge indexing and recording uploads. Billing is usage-based and per active device.
  - Bring Your Own Storage (Apr 2026) keeps MCAP in the customer's cloud.
  - "Agentic data platform" with MCP access launched Aug 18, 2026. — [Foxglove pricing](https://foxglove.dev/pricing); [Foxglove agentic platform blog](https://foxglove.dev/blog/introducing-the-agentic-data-platform-for-physical-ai); [Foxglove data search & curation blog](https://foxglove.dev/blog/data-search-curation)
  - These Foxglove claims come from search snippets because foxglove.dev was blocked.
- **Voxel51 3.0** (Oct 15, 2026): Voxel51 Agent to "search, curate, label, evaluate" physical-AI data. Loads MCAP with all sensors synced on one timeline and queries across episode corpora. Its glossary frames physical-AI curation as working on "time-synchronized multimodal episodes rather than rows and documents". — [vmblog](https://vmblog.com/?p=87731); [engineering.com](https://www.engineering.com/voxel51-3-0-expands-platform-for-physical-ai-datasets/); [Voxel51 glossary](https://voxel51.com/glossary/physical-ai-data-curation)
- **Applied Intuition Data Explorer (AV)**: natural-language search over fleet logs (e.g., "cyclists at night", "construction zones") using contrastive embeddings plus Apache Spark nearest-neighbor search, with hybrid filters on structured perception outputs and ego pose. — [Applied Intuition blog, Mar 2025](https://www.appliedintuition.com/blog/ai-for-mining-massive-autonomy-datasets); [Data Explorer](https://www.appliedintuition.com/products/data-explorer)
- **Data engines (AV)**: models flag uncertain or rare scenarios and route them into an automated retrieval and retraining loop. — [Waymo blog 2026](https://waymo.com/blog/2026/08/10ailessons/)
- **ALOHA 2**: sessions shut down automatically when data is missing "to ensure downstream learning pipelines always receive complete data". This is an example of enforcing quality at capture time. — [ALOHA 2, arXiv 2405.02292 (2024)](https://arxiv.org/pdf/2405.02292)

### Inferences
- No single format spans capture to training. Teams record MCAP or rosbag, then convert to LeRobot, RLDS, Zarr or Lance for training, and each conversion is lossy and error-prone around time alignment.
- Embedding-based episode search is productized in AV (Applied Intuition) and arriving in robotics (Voxel51, Foxglove agentic). In the open-source stack it is still DIY: Rerun plus LanceDB, or Lance indices that you build yourself.

### Gaps
- No public detail turned up on how PI, Tesla Optimus, Figure or 1X curate internally, for example failure mining or success labels.
- Not covered in this pass: WebDataset usage in robotics, and Segments.ai or Nomic offerings.

## 3. Pain points: upload, cross-cloud movement, GPU starvation, egress, versioning

### Takeaway
The best-evidenced pains:
1. **Video decode starves GPUs.** LeRobot users report the dataloader taking longer than backprop. Some fall back to raw images despite roughly 10x storage, and the issue was closed as "not planned".
2. **Raw upload from robots is impractical.** Teams record to local NVMe, upload at the dock, and filter at the edge.
3. **Egress makes data stick to the hyperscaler** while GPUs move to neoclouds: about $92k per PB out of AWS at list price.

Versioning and lineage ("which data trained which policy") is a widely mentioned need, but this pass found no concrete public evidence for it.

### Cited Findings
- **GPU starvation from video decode** (LeRobot issue #1623, Jul 29, 2025):
  - SmolVLA training on a server with hundreds of cores had a dataloader step of about 1 s against about 0.7 s for backprop, with 4×480p Aloha camera streams.
  - AV1 (libsvtav1) loads were roughly 5x slower than raw images (about 210–238 ms vs 39–47 ms per item). H.264 and HEVC were faster but still 2–5x slower than images.
  - Adding workers reduced throughput.
  - The workaround was switching to image datasets despite the storage cost: video was about 0.5–1.3 MB vs about 11.4 MB for images.
  - A contributor suggested NVDEC hardware decoding. A stale bot closed the issue on Apr 6, 2026 without a fix. — [GitHub lerobot#1623](https://github.com/huggingface/lerobot/issues/1623)
- A related issue reports a fast dataloader for ACT but "VERY slow" loading for SmolVLA and Diffusion Policy. Per the search summary, another report has training pausing periodically with GPU utilization at 0% and video decode at about 92% of data-loading time. — [GitHub lerobot#1488](https://github.com/huggingface/lerobot/issues/1488)
- A 2026 survey says LeRobot video-backed records "require temporal frame decoding during batch construction, which can leave GPUs input-starved". — [Physical AI survey, arXiv 2610.21171](https://arxiv.org/pdf/2610.21171)
- **Workarounds for decode bottlenecks**:
  - Anyscale/Ray puts decoding and preprocessing on autoscaled CPU workers that feed GPU workers, and adds CPU nodes when decode is the bottleneck. — [Anyscale VLA blog](https://www.anyscale.com/blog/vision-language-action-pipelines-vla-robotics-ray-anyscale)
  - Older video-training work found standard pipelines reach about 25% GPU utilization (100–120 clips/s). — [arXiv 2309.16669 (2023, older)](https://arxiv.org/pdf/2309.16669)
  - FFCV showed processing during reads raises ImageNet load time from 70 s to 1200 s. — [FFCV arXiv 2306.12517 (2023, older)](https://arxiv.org/pdf/2306.12517)
- **Robot-to-cloud upload**:
  - Uploading all raw robot data is "generally impractical". Teams compress, preprocess or train locally. — [DEV: Cloud Robot Architecture](https://dev.to/richard_minsoogo/amr-ai-and-embodied-intelligence-ch19-cloud-robot-architecture-en-4p6m)
  - Common pattern: local NVMe for capture, then site NAS, then object storage, with large transfers deferred until the robot reaches a high-bandwidth dock. Bulk uploads must be throttled so they do not interfere with teleop and navigation traffic. — [DEV: NAS and Object Storage](https://dev.to/richard_minsoogo/robot-database-and-storage-ch07-nas-and-object-storage-en-1p6g)
  - A vendor claims edge reduction cuts visual-data costs about 10x. Its figures rest on assumptions. — [Merklebot](https://merklebot.com/blog/hybrid-cloud-storage-for-robotics.html)
  - A mobile-manipulator paper (Nov 2026) proposes running the whole recording and processing pipeline onboard with dedicated SSD storage, then transferring only the final Zarr and cleaned rosbags. — [arXiv 2611.24499](https://arxiv.org/pdf/2611.24499)
  - Foxglove's edge agent with selective range import is the commercial answer to the same problem. — [Foxglove pricing](https://foxglove.dev/pricing)
- **Egress and data gravity** (vendor sources with a stake in the answer):
  - Cost examples: 100 TB out of S3 is about $7,800, 500 TB is about $29.5k, and 1 PB out of AWS is about $92k. Hyperscaler list rates are $0.087–0.12/GB, versus $0 at many neoclouds (Lambda and Runpod list no transfer fees).
  - Data-parallel training re-reads datasets, which multiplies cross-cloud cost. Enterprises move compute to neoclouds but "leave training data on AWS". — [Akave blog](https://akave.com/blog/why-your-enterprise-customers-still-have-data-on-aws-after-signing-gpus-with-you); [computestacker](https://computestacker.com/insights/hidden-costs-gpu-cloud/); [gpuseeker](https://gpuseeker.com/2026/01/03/neocloud-vs-hyperscalers-in-ai-part-3-the-hidden-cost-of-free-and-why-its-killing-your-ai-roi/)
  - CoreWeave runs a "Zero Egress Migration" program that covers old-cloud egress for transfers above 1 PB/day.
  - The EU Data Act bans switching charges from Jan 12, 2027, but egress for ongoing parallel multi-cloud use can still be charged. — [rajatpandit.com](https://rajatpandit.com/ai-infrastructure/multi-cloud-gpu-arbitrage/); [datastorage.com](https://datastorage.com/articles/the-great-divergence-gpus-are-moving-into-the-cloud-while-data-moves-out/)
  - Common workaround: cache data on neocloud-local storage and run many epochs or experiments against it to amortize one-time egress.
- **Curation at scale is compute-heavy**: NVIDIA says curating 20M hours takes 3.4 years on unoptimized CPU pipelines vs 2 weeks on Blackwell GPUs. — [NVIDIA developer blog](https://developer.nvidia.com/blog/advancing-physical-ai-with-nvidia-cosmos-world-foundation-model-platform)

### Inferences
- "Data follows the GPUs" has three layers with different solutions:
  1. **Edge to cloud**: bandwidth-limited, solved by edge buffering, docking uploads and selective import.
  2. **Cloud to cloud**: cost-limited by egress, solved by migration subsidies, zero-egress neoclouds and caching.
  3. **Storage to GPU**: decode- and IO-limited, solved by chunked formats, streaming, CPU decode fleets, NVDEC, or images instead of video.
- Each layer is served by different vendors, and none spans all three.
- Video compression saves 10–20x storage and transfer but moves the cost to CPU decode at training time. Teams trade storage cost against GPU idle time.

### Gaps
- No public, specific quotes turned up about versioning or lineage ("which data trained which policy") from robotics engineers. Likely sources are HF forum, Discord or talks, which could not be reached or found.
- No Reddit or HN practitioner threads surfaced.
- No hard data on Wi-Fi or LTE upload rates from real deployments.

## 4. Companies serving the niche: what they cover and what they don't

### Takeaway
Vendors cluster into five groups:
- **Log and visualization platforms** (Foxglove, Rerun): edge capture, indexing, playback. Weaker on training-data serving.
- **Curation and labeling platforms** (Voxel51, Encord, Segments.ai, Applied Intuition): search, embeddings, labels.
- **Data collection and "data engine" services** (Scale, GenRobot, Mecka, Ropedia, XDOF): producing demonstrations.
- **Formats and storage** (Hugging Face LeRobot Hub and buckets, LanceDB/Lance, Quobyte/VAST for AV): format and storage layers.
- **NVIDIA** (Cosmos, NeMo Curator): GPU-accelerated video curation.

None of the sources reviewed showed a vendor selling cross-cloud data placement or caching close to the GPU as a robotics-specific product.

### Cited Findings
- **Foxglove**: MCAP creator. Offers an edge agent, cloud indexing and visualization, BYO storage (Apr 2026), and an agentic platform with MCP (Aug 2026). Pricing is usage- and device-based. — [Foxglove blog](https://foxglove.dev/blog/introducing-the-agentic-data-platform-for-physical-ai); [Foxglove 2.0 pricing discussion](https://discourse.openrobotics.org/t/foxglove-2-0-integrated-ui-new-pricing-and-open-source-changes/36583)
- **Rerun**: open-source visualization and data model, plus a "Data Platform" with a catalog. Exports to LeRobot. Search relies on external vector stores. — [Rerun docs](https://rerun.io/docs/howto/query-and-transform/lerobot_export)
- **Voxel51**: 3.0 release (Oct 2026) with agent, MCAP ingestion, episode-level curation and free self-service. — [engineering.com](https://www.engineering.com/voxel51-3-0-expands-platform-for-physical-ai-datasets/)
- **Encord**: physical-AI platform launched Jun 2025. €50M/$60M Series C in Feb 2026 to "manage, curate, annotate, and align" multimodal data (video, sensor, 3D). No MCAP claim was found. — [Business Wire](https://www.businesswire.com/news/home/20250612297482/en/Encord-Launches-Unified-Platform-to-Accelerate-Physical-AI-Development-Across-Robotics-Autonomous-Vehicles-and-Drones); [The Next Web](https://thenextweb.com/news/encord-raises-e50m-to-build-the-data-layer-for-physical-ai)
- **Scale AI**: physical-AI Data Engine (Sept 2025) collecting more than 1000 hours per day. Partnered with Universal Robots (Mar 2026) and co-led the EgoVerse human-demo dataset (Mar 2026). — [Scale blog](https://scale.com/blog/physical-ai); [Scale EgoVerse](https://scale.com/blog/egoverse)
- **Applied Intuition**: Data Explorer and log management for AV/ADAS, with embedding search over fleet logs. — [Log Management Handbook](https://appliedintuition.com/blog/log-management-handbook-part-1)
- **Data-collection startups**:
  - GenRobot, $100M (Matrix platform syncs, cleans and labels demos). — [Robotics & Automation News](https://roboticsandautomationnews.com/2026/11/10/genrobot-ai-raises-100-million-to-expand-robot-training-data-infrastructure/106905/)
  - Mecka, $60M Series B led by Sequoia; reports more than $100M run-rate revenue. — [The AI Insider](https://theaiinsider.tech/2026/10/08/mecka-raises-60m-in-series-b-funding-to-build-data-and-deployment-infrastructure-for-robots/)
  - Ropedia, $30M (capture, QA, annotation, model-ready prep). — [Tech Startups](https://techstartups.com/2026/07/23/ropedia-raises-30m-to-build-the-data-infrastructure-powering-physical-ai-and-robotics/)
  - XDOF, a reported $128M Series B. This comes from a single secondary source. — [newmarketpitch](https://newmarketpitch.com/blogs/news/ai-training-data-top-startups-fundraising)
- **NVIDIA**: NeMo Curator for GPU video curation at 100+ PB, plus the open Physical AI dataset. — [NVIDIA open Physical AI dataset](https://blogs.nvidia.com/blog/open-physical-ai-dataset)
- **AV storage vendors**: VAST Data markets to "leading AV companies", and Quobyte supports Zoox. — [VAST blog](https://www.vastdata.com/blog/why-the-worlds-leading-autonomous-vehicle-companies-run-on-vast); [Blocks & Files](https://www.blocksandfiles.com/ai-ml/2025/07/01/quobyte-storage-powers-zoox-robotaxi-training/1607122)

### Inferences
- **Gaps in vendor coverage**:
  - Moving or caching episode datasets next to whichever GPU cluster (hyperscaler or neocloud) runs training.
  - Decode-efficient serving that keeps GPUs fed from compressed video.
  - Lineage linking dataset versions and curated subsets to trained policy checkpoints.
- Foxglove and Rerun stop at curation and export. Voxel51 and Encord stop at labeling and curation. Hugging Face covers storage and streaming but has known decode bottlenecks.
- Collection vendors are raising the largest rounds. That suggests data volume will keep growing faster than infrastructure tooling matures.

### Gaps
- Not researched: Segments.ai, Nomic, Weights & Biases or DVC/LakeFS use in robotics, and Labelbox's physical-AI offering.
- No primary statement turned up from any vendor that claims to solve multi-cloud data placement for robot training.
