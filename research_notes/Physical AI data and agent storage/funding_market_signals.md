# Investment and Market Signals: Physical-AI Data Tooling and Agent Infrastructure/Storage (2024–2026)

Method note: compiled from WebSearch result summaries in Nov 2026. Full-page fetches were not possible: dealroom.co failed DNS resolution under the session network policy, so Dealroom-only items (Daytona Series B, some Modal details) could not be checked against the full article. Bloomberg, The Information and PitchBook are paywalled and were seen only through headlines and secondary coverage. Treat items marked "secondary only" or "unconfirmed" as needing a check before publication.

## Physical AI / robotics data infrastructure funding, and robot foundation model funding as a demand indicator

### Takeaway
Capital in physical AI is concentrated in robot foundation-model and humanoid companies, valued in the tens of billions. Figure was at $39B in Sep 2025 and Skild at $14B+ in Jan 2026. Physical Intelligence was at $5.6B in Nov 2025, and reports put its next round at $11B or more. These labs drive demand for data. A new wave of 2026 rounds went to data collection (teleoperation, egocentric and human-motion data) at $8M–$70M per round, one of them approaching a $1B+ valuation. Data tooling and platforms (Foxglove, Rerun, Encord, Voxel51) raise much smaller rounds, $17M–$60M, at sub-$1B valuations. The money is flowing to the models and to raw data supply. The tooling layer in between is funded, but it is modest and more crowded than its funding suggests.

### Cited Findings
**Robot foundation-model / humanoid companies (demand side)**
- Figure AI raised more than $1B in committed Series C capital at a $39B post-money valuation (announced Sep 16, 2025), led by Parkway Venture Capital with Brookfield, Nvidia and Intel Capital. Its Series B was $675M at $2.6B in Feb 2024. Figure says the money is for its Helix AI platform, BotQ manufacturing, training infrastructure and **data collection** — [Figure press release](https://figure.ai/news/series-c); [SiliconANGLE](https://siliconangle.com/2025/09/16/humanoid-robot-startup-figure-raises-1b-39b-valuation/); [Sacra](https://sacra.com/c/figure-ai/)
- Skild AI raised a $1.4B Series C at a valuation above $14B (Jan 14, 2026), led by SoftBank with Nvidia, Macquarie and 1789 Capital. That roughly tripled the $4.5B valuation of its $135M Series B about 7 months earlier. Total raised is over $1.83B — [TechCrunch](https://www.techcrunch.com/2026/01/14/robotic-software-maker-skild-ai-hits-14b-valuation/); [Crunchbase News](https://news.crunchbase.com/venture/robotics-startup-skild-ai-triples-valuation/)
- Physical Intelligence raised $600M at a $5.6B valuation (Nov 20, 2025) — [Bloomberg](https://www.bloomberg.com/news/articles/2025-11-20/robotics-startup-physical-intelligence-valued-at-5-6-billion-in-new-funding); [SiliconANGLE](https://siliconangle.com/2025/11/20/jeff-bezos-backed-physical-intelligence-raises-600m-improve-ai-robot-brains/)
- Physical Intelligence was in talks in Mar 2026 to raise about $1B at more than $11B — [Bloomberg Law](https://news.bloomberglaw.com/artificial-intelligence/ai-robotics-lab-in-talks-to-nab-1-billion-at-11-billion-value). DefiLlama lists a $1.05B Series C at $11B closing May 21, 2026 ([DefiLlama](https://defillama.com/pre-ipo/physical-intelligence)), but that is an aggregator and I found no primary confirmation. Sacra reports talks in Oct 2026 at about $20B ([Sacra](https://sacra.com/c/physical-intelligence/)), from a single source and unverified.

**Data collection / teleoperation / egocentric data (2026 wave)**
- XDOF raised $70M (Jun 17, 2026) from a16z, Lux, Spark, Thrive and WndrCo. It released ABC-130K, which it calls the largest open-source bimanual manipulation dataset, and its founders built the GELLO teleoperation system. TechCrunch says AI labs are already paying XDOF for data and that it was in late-stage talks for a Series B at about $1.2B — [TechCrunch](https://techcrunch.com/2026/06/17/collecting-robot-training-data-is-dirty-unglamorous-work-some-ai-labs-are-already-paying-xdof-to-do-it/); [SiliconANGLE](https://siliconangle.com/2026/06/17/robotic-teleoperation-data-startup-xdof-launches-70m-funding/)
- Mecka AI raised $60M for human-motion data to train humanoids. Fortune called it a Series A in Jun 2026, and a later outlet called it a $60M Series B in Oct 2026. The round labels conflict — [Fortune](https://fortune.com/2026/06/01/mecka-ai-series-a-60-million-robotics-data-training/); [American Bazaar](https://americanbazaaronline.com/2026/10/08/mecka-ai-raises-60-million-to-teach-humanoid-robots-how-humans-move-489658/)
- Ropedia (Singapore) raised $22M for human-centric data collection for embodied AI (Jul 2026) — [The Robot Report](https://www.therobotreport.com/ropedia-raises-22m-scale-data-collection-training-robots/)
- Maxinsights raised a $30M seed led by Peak XV. Its contractors wear cameras to record everyday chores as first-person data, and it says it supplied data for Genesis AI's model. The date was unclear in the results — [The Next Web](https://thenextweb.com/news/maxinsights-30m-seed-robot-training-data)
- Human Archive raised $8.2M (May 26, 2026) — [SiliconANGLE](https://siliconangle.com/2026/05/26/ai-training-data-provider-human-archive-raises-8-2m/)
- PrismaX launched with $11M for virtual datasets for robotics foundation models — [The Robot Report](https://www.therobotreport.com/prismax-launches-with-11m-to-scale-virtual-datasets-for-robotics-foundation-models/)
- Startup Fortune framed robot training data as a new startup category (Jul 2026) — [Startup Fortune](https://startupfortune.com/mecka-ai-turns-robot-training-data-into-a-startup-category/)

**Data tooling / platforms (logging, visualization, curation, annotation)**
- Foxglove raised a $40M Series B led by Bessemer (Nov 12, 2025) for its robotics data and observability platform, after a $3.7M seed (Amplify) and a $15M Series A (Eclipse, 2022). Total raised is over $58M — [BusinessWire](https://www.businesswire.com/news/home/20251112126106/en/Foxglove-Raises-%2440-Million-Series-B-to-Power-the-Future-of-Physical-AI); [The Robot Report](https://www.therobotreport.com/foxglove-raises-40m-scale-data-platform-roboticists/)
- Rerun (Stockholm) raised a $17M seed (Mar 20, 2025) to build an open-source data stack for physical AI. Total is about $20.2M — [TechCrunch](https://techcrunch.com/2025/03/20/reruns-open-source-ai-platform-for-robots-drones-and-cars-revs-up-with-17m-seed/); [Rerun blog](https://rerun.io/blog/physical-ai-data)
- Encord raised a $60M Series C led by Wellington (Feb 26, 2026). Total is $110M, and a co-founder put the post-money valuation at about $550M. Encord says its platform data grew from about 1PB to more than 5PB in 12–18 months and that physical-AI revenue grew 10x. Customers include Woven by Toyota and Skydio — [SiliconANGLE](https://siliconangle.com/2026/02/26/physical-ai-data-infrastructure-startup-encord-lands-60m-accelerate-intelligent-robot-drone-development/); [Encord blog](https://encord.com/blog/encord-announces-60-million-series-c); [Tech Funding News](https://techfundingnews.com/encord-scale-ai-rival-60m-physical-ai-data/)
- Voxel51 positions itself as a "multimodal data platform for physical AI" and published a State of Visual and Physical AI survey (May 2026). Total raised is about $48.8M through a Series B. I found no 2025–2026 round — [CB Insights](https://www.cbinsights.com/investor/voxel51)
- Scale AI: Meta invested about $14.3B for a 49% stake (Jun 2025), valuing Scale at more than $29B — [Bloomberg](https://www.bloomberg.com/news/articles/2025-06-13/meta-announces-scale-ai-investment-recruits-ceo-to-ai-unit). Google and OpenAI then reportedly wound down work with Scale, and Scale cut about 200 staff (14%) and 500 contractors — [TechRepublic](https://www.techrepublic.com/article/news-scale-ai-layoffs/); [Time](https://time.com/7294699/meta-scale-ai-data-industry/)

### Inferences
- The demand signal is very strong. Figure, Skild and Physical Intelligence together have raised several billion dollars since 2024, and Figure explicitly budgets for data collection. This spend reaches data suppliers (XDOF, Mecka, Maxinsights) more directly than tooling vendors.
- Tooling (Foxglove, Rerun, Encord, Voxel51) is a real but small category, with total raises of roughly $20M–$110M each. Encord's reported 10x growth in physical-AI revenue is the strongest company-reported demand metric for tooling.
- Scale AI's neutrality problem after Meta's stake likely opened room for independent vendors such as Encord, which explicitly positions itself as a Scale rival. That is an inference: the sources do not quantify any customer switching to physical-AI vendors.
- Crowding: there are at least 6 funded robot-data collection startups in 2026 alone, plus 4 or more tooling platforms, plus incumbents (Scale, Labelbox). The open-source tools (Rerun, Foxglove's heritage) and open datasets (XDOF's ABC-130K) put pressure on pricing.

### Gaps
- Nvidia Cosmos and other simulation and synthetic-data companies were not researched: I found no funding data in my searches.
- Scale AI's physical-AI revenue and robotics data business were not found.
- No primary source confirms Physical Intelligence's $11B close or the $20B talks.
- Robot foundation-model companies' actual data spend, in dollars, is not disclosed anywhere I found.
- Figure post-Sep 2025 rounds: none found.

## AI storage / data infrastructure (VAST, Weka, DDN, Tigris, LanceDB, Hugging Face, Alluxio, JuiceFS)

### Takeaway
AI storage has drawn the largest late-stage marks outside model labs. VAST tripled to $30B in Apr 2026 with more than $500M of committed ARR, and DDN was valued at $5B by Blackstone in Jan 2025. Weka has not reported a new mark since $1.6B in May 2024, and it lost its CTO in Oct 2026. Newer object-storage and multimodal-lakehouse startups aimed at AI workloads (Tigris, LanceDB) are raising Series A and B rounds of $25M–$57.5M.

### Cited Findings
- VAST Data raised a $1B Series F at a $30B valuation (Apr 22, 2026), up from $9.1B (Series E, Dec 2023). Drive Capital led, with Access Industries co-leading and Nvidia, Fidelity and NEA participating. The round mixed primary and secondary, and The Register reported more than half went to staff and early investors. VAST reports more than $4B in cumulative bookings and more than $500M in committed ARR at FY2026 end, and is reportedly mulling an IPO — [VAST press release](https://www.vastdata.com/press-releases/vast-series-f-financing-at-30-billion-valuation); [Bloomberg](https://www.bloomberg.com/news/articles/2026-04-22/nvidia-backed-vast-data-raises-1-billion-triples-valuation-to-30-billion); [The Next Web](https://thenextweb.com/news/vast-data-1b-raise-30b-valuation-nvidia-ai-storage); [Bloomberg Law (IPO)](https://news.bloomberglaw.com/private-equity/nvidia-backed-vast-data-triples-value-to-30-billion-mulls-ipo). CB Insights lists the Series F as $500M dated Mar 10, 2026, which conflicts with the other sources — [CB Insights](https://www.cbinsights.com/company/vast-data/financials)
- DDN: Blackstone invested $300M at a $5B valuation (Jan 8–9, 2025), DDN's first outside capital, for a stake of roughly 6% — [Blackstone](https://www.blackstone.com/news/press/blackstone-invests-300-million-at-a-5-billion-valuation-in-ddn-ai-and-data-intelligence-solutions-leader-to-fuel-further-rapid-growth/); [Blocks & Files](https://www.blocksandfiles.com/ai-ml/2025/01/09/blackstone-invests-300m-in-ddn-to-boost-ai-storage-business/1588925)
- Weka raised a $140M Series E at $1.6B (May 2024), led by Valor. Its prior round was at $750M (Nov 2022). I found no 2025–2026 round. Total raised is reported as $373M ([CB Insights](https://www.cbinsights.com/company/wekaio/financials)) or $465M ([Simplify](https://simplify.jobs/c/WekaIO)), which conflict — [Weka](https://www.weka.io/news/weka-nets-140m-in-series-e-funding-at-1-6b-valuation); [TechCrunch](https://techcrunch.com/2024/05/15/weka-raises-140m-as-the-ai-boom-bolsters-data-platforms). Search summaries reported a CTO departure in Oct 2026, possibly [SiliconANGLE](https://siliconangle.com/?p=854396), but I could not open the article to confirm.
- Tigris Data raised a $25M Series A led by Spark Capital with a16z (Oct 9, 2025). The company positions itself as distributed, AI-optimized object storage against "Big Cloud" and is expanding to London, Frankfurt and Singapore — [TechCrunch](https://techcrunch.com/2025/10/09/this-distributed-data-storage-startup-wants-to-take-on-big-cloud/); [Tigris blog](https://www.tigrisdata.com/blog/series-a/)
- LanceDB raised a $57.5M Series B led by Bessemer and Innovation Endeavors (Nov 17, 2026), after a $30M Series A led by Theory Ventures (Jun 24, 2025). Total is $98.5M, and Microsoft AI is a reported customer. It positions itself as a multimodal AI data lakehouse — [LetsDataScience](https://letsdatascience.com/news/lancedb-raises-575m-series-b-for-multimodal-ai-data-lakehous-42185af3); [FourWeekMBA](https://fourweekmba.com/ai-lancedb-raises-57-5m-1-9x-its-a-microsoft-ai-a-customer/) (secondary sources only)
- Market size for AI-powered storage varies widely by definition. Fortune Business Insights estimates $35.9B (2025) growing to $271.3B (2034) at a 25.2% CAGR. Grand View Research estimates $30.6B (2024) with a 25.9% CAGR to 2030. Market Research Future projects $17.7B (2024) to $55.3B (2032) at a 15.3% CAGR. Research and Markets estimates $32.0B (2026) at only a 5.35% CAGR to $43.8B (2032) — [MarketResearch.com / Grand View](https://www.marketresearch.com/Grand-View-Research-v4060/AI-Powered-Storage-Size-Share-41336722); [Market Research Future](https://www.marketresearchfuture.com/reports/ai-powered-storage-market-8703); [Research and Markets](https://www.researchandmarkets.com/report/ai-powered-storage); [Allied](https://www.alliedmarketresearch.com/ai-powered-storage-market-A09518)

### Inferences
- VAST's $500M+ committed ARR at a $30B valuation (about 60x committed ARR) shows investors pricing the data layer as a strategic AI bottleneck rather than as commodity storage. The heavy secondary component suggests some insider liquidity-taking at the top.
- The incumbent tier is consolidating around a few winners (VAST, DDN). Weka's static valuation and executive departure are mild warning signals.
- Analyst market sizes ($17B–$45B for 2025–26) disagree on scope, mixing hardware and software. They should be cited as ranges, with the caveat that these are low-transparency syndicated reports.

### Gaps
- I did not research recent funding or exits for Hugging Face, Alluxio or JuiceFS (Juicedata), and none surfaced in my searches.
- I could not confirm the Weka CTO departure details.
- Hyperscaler storage moves (S3 Vectors, S3 Tables, etc.) as platform risk were not researched in this pass.

## Agent infrastructure (sandboxes, compute, memory, browsers, databases)

### Takeaway
Agent infrastructure is the hottest and fastest-repricing segment. Modal went from $1.1B (fall 2025) to $4.65B (May 2026), and reports put it at $15.75B in Oct 2026 on a claimed run rate above $1B. Sandbox players (E2B, Daytona) and browsers (Browserbase) raised $21M–$60M, with Daytona reportedly reaching a $1B valuation. Memory startups (Mem0, Letta, Zep) remain small at $10M–$24M. Database platforms bought into agent workloads early: Databricks bought Neon for about $1B, and Snowflake bought Crunchy Data for about $250M.

### Cited Findings
**Compute / sandboxes**
- Modal Labs raised a $355M Series C at $4.65B (May 21, 2026), led by General Catalyst and Redpoint. The round was priced in two tranches, the first at $2.5B, up from $1.1B in fall 2025 — [SiliconANGLE](https://siliconangle.com/2026/05/21/serverless-ai-infrastructure-startup-modal-labs-seals-355m-funding-round/); [The Star / Reuters exclusive](https://www.thestar.com.my/tech/tech-news/2026/05/22/exclusive-modal-labs-valued-at-465-billion-as-ai-coding-takes-off)
- A Modal Series D of a reported $750M at $15.75B post-money (Oct 14, 2026), with a claimed annualized revenue above $1B, appears only in secondary write-ups and is unconfirmed by a primary source — [FourWeekMBA](https://fourweekmba.com/ai-modal-tops-1b-run-rate-raises-750m-at-15-75b-valuation/); [Crypto Briefing (as "in talks")](https://cryptobriefing.com/modal-labs-750m-funding-16b-valuation/)
- E2B raised a $21M Series A led by Insight Partners (Jul 28, 2025). Total is about $32M, and the company claims usage by 88% of the Fortune 100. I found no 2026 round — [E2B blog](https://e2b.dev/blog/series-a); [VentureBeat](https://venturebeat.com/ai/how-e2b-became-essential-to-88-of-fortune-100-companies-and-raised-21-million)
- Daytona raised a $24M Series A led by FirstMark (Feb 5–6, 2026) — [Tech.eu](https://tech.eu/2026/02/06/daytona-raises-24m-series-a-to-build-agent-native-compute-infrastructure/). A reported $60M Series B at a $1B valuation (Oct 2026, total about $91M) is supported only by Dealroom and Sacra ([Sacra](https://sacra.com/c/daytona/)). A separate Dealroom item cites a $48.3M Series B from an SEC filing. The figures are unconfirmed, and dealroom.co was blocked for me.

**Browsers**
- Browserbase raised a $40M Series B at a $300M post-money valuation (Jun 2025), led by Notable Capital with CRV and Kleiner Perkins. That was nearly 4x its Series A valuation, and total raised is about $67.5M — [SiliconANGLE](https://siliconangle.com/2025/06/17/browserbase-reels-40m-browser-automation-tools); [Browserbase blog](https://browserbase.com/blog/series-b-and-beyond); [Sacra](https://sacra.com/c/browserbase)

**Memory / state**
- Mem0 raised $24M in combined seed ($3.9M, Kindred) and Series A ($20M, Basis Set, with Peak XV, GitHub Fund and YC), announced Oct 28, 2025 — [TechCrunch](https://techcrunch.com/2025/10/28/mem0-raises-24m-from-yc-peak-xv-and-basis-set-to-build-the-memory-layer-for-ai-apps); [Mem0](https://mem0.ai/series-a)
- Letta raised a $10M seed led by Felicis (Sep 2024) as a spinout of the Berkeley AI Research lab that built MemGPT. I found no later round — [PR Newswire](https://prnewswire.com/news-releases/berkeley-ai-research-lab-spinout-letta-raises-10m-seed-financing-led-by-felicis-to-build-ai-with-memory-302257004.html)
- Turso launched AgentFS, an open-source SDK that stores all agent state, including the filesystem, in a single SQLite database. Turso is repositioning as a "database for agents" — [Turso blog](https://turso.tech/blog/agentfs); [GitHub](https://github.com/tursodatabase/agentfs); [yage.ai analysis](https://yage.ai/share/turso-agent-database-product-bet-en-20260713.html)

**Databases / M&A**
- Databricks agreed to acquire Neon for about $1B (May 2025). Databricks said more than 80% of Neon databases were created by AI agents, a company-reported figure — [TechTarget](https://www.techtarget.com/searchdatamanagement/news/366623864/Databricks-adds-Postgres-database-with-1B-Neon-acquisition); [Crunchbase News](https://news.crunchbase.com/ma/databricks-billion-dollar-neon-acquisition/)
- Snowflake acquired Crunchy Data for a reported $250M (Jun 2025) to build Snowflake Postgres — [The Register](https://www.theregister.com/2025/06/10/snowflake_and_databricks_bank_postgresql)

**Market size (agent infrastructure)**
- Knowledge Sourcing Intelligence puts AI agent infrastructure at $2.3B (2026), growing to $14.3B (2031) at a 44.1% CAGR. Its segments include "State and Memory" and "Execution and Runtime" — [KSI](https://www.knowledge-sourcing.com/report/ai-agent-infrastructure-market)
- Mordor Intelligence puts enterprise agent infrastructure at $0.54B (2026), growing to $4.39B (2031) at a 52.1% CAGR — [Mordor](https://www.mordorintelligence.com/industry-reports/enterprise-agent-infrastructure-market)
- A GII listing puts agentic AI infrastructure, broadly defined, at $37.0B (2026), growing to $376.8B (2032) — [GII](https://www.giiresearch.com/report/ires2170966-agentic-ai-infrastructure-market-global-forecast.html)
- The Next Web audited agent-economy forecasts and found them wildly inconsistent — [The Next Web](https://thenextweb.com/news/auditing-agent-economy-agentic-ai-forecasts)

### Inferences
- The infrastructure dollars in this segment go mostly to general compute and runtime (Modal), not to sandbox-only or memory-only vendors. Pure sandbox and memory companies have raised less than $100M each, which suggests they are features at risk of being absorbed, or are still early.
- The Neon acquisition (where Databricks says 80% of databases are agent-created) is the clearest priced signal that agent-generated data and state has strategic value to data platforms.
- Crowding is high in sandboxes (E2B, Daytona, Modal Sandboxes, plus hyperscaler offerings) and memory (Mem0, Letta, Zep, plus model-native memory). Agent filesystems and state stores (Turso AgentFS) are newer and less funded.
- Agent infrastructure market sizes span two orders of magnitude, from $0.5B to $37B for 2026, so any single figure should be presented only alongside its definition.

### Gaps
- I found no funding data for Zep or Turso in 2025–2026.
- YC batches with agent-storage or filesystem themes were not researched, because I could not access the YC directory in time.
- The Daytona Series B and Modal Series D are unconfirmed by primary sources.
- I did not search for a Hugging Face funding update (its last known round, $235M at $4.5B in Aug 2023, is from training data and outside the window).

## Consolidation and platform risk (hyperscalers, model providers)

### Takeaway
Platform risk is concrete. AWS made Bedrock AgentCore generally available in Oct 2025, with managed Code Interpreter sandboxes, Memory, Browser, Runtime and Identity, a direct substitute for the E2B, Browserbase and Mem0 layers. Model labs are buying agent-infrastructure teams and shutting down their products: OpenAI took InstantDB and Cirrus Labs, and Anthropic took Vercept. Data platforms (Databricks, Snowflake) consolidated Postgres for agents. On the robotics side, Meta's Scale stake shows how vendor neutrality can collapse overnight.

### Cited Findings
- AWS Bedrock AgentCore is generally available (Oct 13, 2025 update). It includes Code Interpreter, a fully managed service in which agents run code in isolated sandboxes, plus Memory, Browser, Gateway, Runtime and Identity. Later releases added metadata filtering on long-term memory — [AWS News Blog](https://aws.amazon.com/blogs/aws/introducing-amazon-bedrock-agentcore-securely-deploy-and-operate-ai-agents-at-any-scale); [AWS Code Interpreter blog](https://aws.amazon.com/blogs/machine-learning/introducing-the-amazon-bedrock-agentcore-code-interpreter/); [AgentCore FAQ](https://aws.amazon.com/bedrock/agentcore/faqs/)
- OpenAI acqui-hired the InstantDB team for agent state management and is shutting down InstantDB's cloud service (2026) — [Dealroom headline](https://dealroom.co/news/146358-openai-buys-instantdb-team-to-power-agent-infrastructure/) (search snippet only; not fetchable)
- Cirrus Labs joined OpenAI's "Agent Infrastructure" team (Apr 7, 2026), and Cirrus CI was set to shut down on Jun 1 — search result summary; the primary link was not retrieved, so treat as unconfirmed
- Anthropic acquired the Seattle computer-use agent startup Vercept (Feb 2026), and its Vy desktop app was shut down — [GeekWire](https://www.geekwire.com/2026/anthropic-acquires-vercept-in-early-exit-for-one-of-seattles-standout-ai-startups/)
- OpenAI agreed to acquire the training-tracking company Neptune — [InfoWorld](https://www.infoworld.com/article/4101200/openai-to-acquire-ai-training-tracker-neptune.html)
- Databricks bought Neon and Snowflake bought Crunchy Data in 2025 (see the agent infrastructure section) — [The Register](https://www.theregister.com/2025/06/10/snowflake_and_databricks_bank_postgresql)
- After Meta's 49% stake in Scale AI, major lab customers reportedly pulled back and Scale had layoffs — [TechRepublic](https://www.techrepublic.com/article/news-scale-ai-layoffs/)
- Nvidia invests across the stack: it backed VAST, Skild and Figure — [The Next Web](https://thenextweb.com/news/vast-data-1b-raise-30b-valuation-nvidia-ai-storage); [TechCrunch](https://www.techcrunch.com/2026/01/14/robotic-software-maker-skild-ai-hits-14b-valuation/); [Figure](https://figure.ai/news/series-c)

### Inferences
- In agent infrastructure, the exit pattern for small state and memory startups in 2026 appears to be acqui-hire plus product shutdown by labs (InstantDB, Vercept, Cirrus) rather than large strategic M&A. That is weak evidence of how acquirers value standalone agent-storage products.
- Hyperscaler bundling (AgentCore) caps pricing for commodity sandbox, memory and browser primitives. Independents need to differentiate on developer experience, multi-cloud portability or specialized workloads.
- In physical AI, no hyperscaler has shipped a dominant robot-data platform, as far as I found. The bigger platform risk comes from Nvidia's open models and datasets and the robot foundation-model labs building data pipelines in-house. That is an inference; I did not research Nvidia Cosmos or Isaac directly.

### Gaps
- I did not research native agent features from model providers in this pass: OpenAI and Anthropic hosted code execution and memory, or Google Agent Engine.
- I found no reliable analyst commentary on AgentCore's competitive impact on startups.
- I found no clear shutdowns in robotics data tooling in 2024–2026.
- Vendor-neutral sizing of the robotics data market (data collection, annotation, tooling) was not found.
