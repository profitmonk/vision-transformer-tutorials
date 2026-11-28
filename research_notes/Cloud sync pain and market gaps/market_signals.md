# Consumer Cloud-Storage Market Signals for a New iCloud Drive Competitor

Research date: November 2026. Notes on method: Primary-source fetches (sec.gov, morningstar.com, techcrunch.com) were blocked by the session's network allowlist. Figures below come from search-result extracts of those pages and secondary outlets, so verify headline numbers against the primary filings before publishing. Dates are flagged throughout.

## Market size and share: iCloud, Google One, OneDrive/M365, Dropbox

### Takeaway
The incumbents are huge, and their storage is increasingly sold inside bundles. Google One passed 150M subscriptions (May 2025). Microsoft 365 Consumer is about 89M officially (July 2025) and roughly 95M estimated (2026). Apple reports more than 1.5B paid subscriptions across all services but does not break out iCloud+. Dropbox, the only standalone pure-play, has flat paying users (18.2M) and slipping ARPU. The pure "storage as a product" business is mature and close to zero growth. The growth is in bundles (AI, TV, Office).

### Cited Findings
- **Dropbox Q3 2026 (quarter ended Sept 30, 2026):** 18.20M paying users vs 18.07M a year earlier, about 20K net adds, the "fourth consecutive quarter of paying user growth". ARPU was $138.76 vs $139.07, with the decline attributed to mix shift toward lower-priced plans such as "Simple". — [Dropbox Q3 2026 10-Q (SEC)](https://www.sec.gov/Archives/edgar/data/0001467623/000146762326000061/dbx-20260930.htm); [Morningstar/BusinessWire release](https://www.morningstar.com/news/business-wire/20261105521246/dropbox-announces-third-quarter-2026-results)
- **Dropbox Q3 2026 revenue and outlook:** Revenue $637.3M (+0.5% YoY); total ARR $2.555B (+0.8% YoY). FY2026 revenue guidance raised to $2.528B–$2.531B. Dropbox announced a planned $350M acquisition of Tigris Data, an AI-focused object storage platform. — [Quartr Q3 2026 summary](https://quartr.com/events/dropbox-inc-dbx-q3-2026_3edSLL1V); [Morningstar/BusinessWire](https://www.morningstar.com/news/business-wire/20261105521246/dropbox-announces-third-quarter-2026-results) (only the search extract was seen; the page could not be fetched)
- **Google One:** Passed 150M subscribers (reported May 2025), up from 100M in February 2024, about 50% growth in roughly 15 months. Google credits the AI tier ($19.99/month), which accounts for "millions" of subscriptions. — [9to5Google, May 15 2025](https://9to5google.com/2025/05/15/google-one-150-million/); [AOL/Reuters](https://www.aol.com/google-hits-150-million-users-214820420.html)
  - Caveat: it is unclear whether free trials (e.g. year-long Pixel/student trials) are counted. — [9to5Google](https://9to5google.com/2025/05/15/google-one-150-million/)
- **Microsoft 365 Consumer:** The last official figure was 89M consumer subscribers (July 2025). Microsoft then stopped disclosing the count, and Office-Watch estimates about 95M by mid-2026. — [Office-Watch 2026](https://office-watch.com/2026/microsoft-365-subscribers-2026/)
  - FY26 Q3: M365 Consumer cloud revenue +33%, "driven by growth in revenue per user and Microsoft 365 Consumer subscriber growth of 7%". This followed price increases tied to Copilot bundling. — [Microsoft FY26 Q3 investor page](https://www.microsoft.com/en-us/Investor/earnings/FY-2026-Q3/productivity-and-business-processes-performance)
  - FY26 Q4 (reported July 29 2026): consumer cloud revenue +24%, with no subscriber count disclosed. — [Office-Watch](https://office-watch.com/2026/how-many-consumers-have-microsoft-365/)
- **Apple:** Services revenue hit an all-time high of $31.57B in the September 2026 quarter (+~10% YoY), with iCloud named among the drivers. Apple reported more than 1.5B paid subscriptions. — [TheWrap, Q4 FY2026](https://www.thewrap.com/industry-news/business/apple-earnings-q4-2026/); [PYMNTS 2026](https://www.pymnts.com/apple/2026/apples-record-results-fail-to-ease-growth-concerns/)
  - Per one outlet, new CEO John Ternus cited iCloud+ and a September 2026 move to bundle it with Apple TV and Apple Arcade in 100 countries/regions as a subscriber driver. He also mentioned higher iCloud+ tiers for heavy Siri/Apple Intelligence use. — [TheWrap](https://www.thewrap.com/industry-news/business/apple-earnings-q4-2026/) (single source, not checked against Apple's release)
  - Earlier in 2026, Tim Cook said there would be "upgrade possibilities on iCloud Plus for heavy AI users". — [PYMNTS](https://www.pymnts.com/apple/2026/apples-record-results-fail-to-ease-growth-concerns/)
  - Services was a record $30.0B in the December 2025 quarter (+14%). — [MacRumors, Jan 29 2026](https://www.macrumors.com/2026/01/29/apple-1q-2026-earnings)
- **Proton:** Passed 100M registered users across Mail/VPN/Drive/Pass (registered, not paying). — [European Purpose](https://europeanpurpose.com/news/proton-passes-100-million-users)

### Inferences
- Dropbox's paying base (18.2M) is about 12% of Google One's subscription count. ARPU of about $139/year (about $11.56/month) is high because it is prosumer/team-weighted. The fall in ARPU from cheaper plans suggests consumer price sensitivity at the low end.
- Google One's growth came from AI bundling, not storage demand. Apple is moving the same way (iCloud+ bundled with TV/Arcade, AI tiers), and Microsoft is pushing ARPU via Copilot. A storage-only entrant is competing against products where storage is a bundled sweetener.
- Dropbox buying Tigris (AI object storage) signals that even the pure-play sees growth in AI/infrastructure rather than consumer sync.

### Gaps
- No disclosed iCloud+ subscriber count or iCloud Drive user count; Apple does not break this out. Third-party estimates were not found in reliable form.
- Primary documents (SEC 10-Q/10-K, Apple press release) could not be fetched because sec.gov, morningstar.com and techcrunch.com are blocked in this session's network settings. Allowing them would allow verification.
- Dropbox FY2025 10-K annual paying users/ARPU not separately retrieved. Dropbox does not split consumer vs team paying users in the data seen.
- No reliable total-market size estimate (e.g., Statista consumer cloud storage $) was retrieved.

## Pricing norms and raw storage costs (gross margin for a new entrant)

### Takeaway
Consumer retail has converged on about **$9.99/month for 2TB** (iCloud+, Google One, Dropbox Plus annual), which is about **$5/TB-month**. Privacy players price at or slightly below that (Sync.com about $8/month for 2TB). Lifetime deals (pCloud 2TB about $379–$499) are a recurring growth lever. Raw object storage costs rose in 2026: **Backblaze B2 $6.95/TB-month** (May 2026) and **Wasabi $7.99/TB-month** (July 2026). Cloudflare R2 is about $15/TB-month with free egress. Retail 2TB price per TB is therefore *below* list raw-storage cost, so an entrant on commodity object storage only has margin if users fill a fraction of their quota.

### Cited Findings
- **iCloud+ (US, as of Oct 2026):** 50GB $0.99/month; 200GB $2.99; 2TB $9.99; 6TB $29.99 (per secondary source). — [AllAboutCookies pricing guide](https://allaboutcookies.org/cloud-storage-pricing); [Activepieces iCloud+ 2026](https://www.activepieces.com/blog/icloud-storage-price-2026-every-plan-from-50gb-to-12tb.md); [tech-insider 2026](https://tech-insider.org/best-cloud-storage-google-icloud-dropbox-onedrive-proton-pcloud-2026/)
- **Google One:** 15GB free; 100GB $1.99/month; 2TB Premium $9.99/month. 5TB is reported inconsistently ($19.99 vs $24.99). — [AllAboutCookies](https://allaboutcookies.org/cloud-storage-pricing); [tech-insider](https://tech-insider.org/best-cloud-storage-google-icloud-dropbox-onedrive-proton-pcloud-2026/)
- **Google AI Pro:** $19.99/month (about $200/year), with storage raised from 2TB to **5TB** at the same price. It also bundles Gemini and Google Home Premium. — [PhoneArena](https://www.phonearena.com/news/googles-20-ai-plan-just-got-a-huge-storage-jump-and-the-math-is-hard-to-ignore_id179425); [TechRadar](https://www.techradar.com/ai-platforms-assistants/google-has-doubled-its-storage-allowance-for-its-ai-pro-plan-and-its-just-one-upped-chatgpt-heres-how-they-compare); [Google One AI Premium page](https://one.google.com/about/ai-premium/?authuser=0)
- **Microsoft 365 Personal:** 1TB OneDrive plus Office apps, cited at $6.99/month on an annual plan. A source date and post-Copilot price change may apply, so verify. No standalone 2TB OneDrive tier. — [AllAboutCookies](https://allaboutcookies.org/cloud-storage-pricing)
- **Dropbox Plus 2TB:** $9.99/month billed yearly ($119.88/year). — [Gizmodo cheap cloud storage](https://gizmodo.com/best-cloud-storage/cheap); [Cloudwards comparison](https://cloudwards.net/comparison)
- **Sync.com:** 2TB about $96/year (about $8/month). 200GB is $31.80/year. No lifetime plans. — [Gizmodo](https://gizmodo.com/best-cloud-storage/cheap); [Cloudwards](https://cloudwards.net/comparison)
- **Proton Drive:** Drive Plus 200GB $3.99/month (annual). 2TB is offered via Proton Duo bundle at $14.99/month (12-month billing). — [Cloudwards](https://cloudwards.net/comparison); [AllAboutCookies](https://allaboutcookies.org/cloud-storage-pricing)
- **pCloud lifetime 2TB:** Reportedly raised from $399 to $499 list in Sept 2026, with frequent sales (e.g., $379). Older sale prices were as low as $279. — [AllAboutCookies pCloud review 2026](https://allaboutcookies.org/pcloud-review); [Gizmodo pCloud $499](https://gizmodo.com/your-last-cloud-storage-bill-pclouds-2-tb-lifetime-plan-drops-to-499-2000822053); [Kotaku](https://kotaku.com/forget-dropbox-pclouds-lifetime-cloud-storage-is-60-off-for-valentines-day-2000668653)
- **Free-tier norms among privacy players:** Filen 10GB, Proton Drive 5GB, Internxt 1GB (source is Internxt's own blog). Ente offers 10GB free. — [Internxt blog](https://blog.internxt.com/filen-vs-proton-drive/); [Ente App Store](https://apps.apple.com/app/id1542026904)
- **Raw storage costs (2026):**
  - Backblaze B2 pay-as-you-go: $6.00 → **$6.95/TB-month effective May 1, 2026**. API transaction fees were removed at the same time, and committed contracts are unchanged until renewal. — [Backblaze blog](https://backblaze.com/blog/backblaze-pricing-and-product-updates/)
  - Wasabi: $6.99 → **$7.99/TB-month effective July 1, 2026**, citing hardware, energy and data-center costs. — [Akave analysis](https://akave.com/blog/the-storage-squeeze-why-wasabi-backblaze-and-everpure-are-all-raising-prices-in-2026); [Wasabi comparison](https://wasabi.com/cloud-object-storage/compare/wasabi-vs-backblaze)
  - Cloudflare R2: $0.015/GB-month (about $15/TB) with zero egress; operations are billed beyond a free allowance. — [tech-insider B2 vs Wasabi vs S3 2026](https://tech-insider.org/backblaze-b2-vs-wasabi-vs-s3-2026/)
  - Industry framing: "storage squeeze" with multiple providers raising prices in 2026. — [Akave](https://akave.com/blog/the-storage-squeeze-why-wasabi-backblaze-and-everpure-are-all-raising-prices-in-2026)

### Inferences
- **Unit economics sketch (illustrative, not sourced):** A 2TB plan at $9.99 that the user fills completely costs $13.90/month on B2 or $15.98 on Wasabi before redundancy, egress, payment fees (about 3–30% if sold via App Store in-app purchase) and support. That is a negative gross margin. Margin only appears if average utilization is low (e.g., 25% of quota is about 0.5TB, about $3.50/month raw) or if the entrant runs its own hardware or negotiates committed pricing.
- Lifetime deals (pCloud) front-load cash but create a perpetual liability, and they work best with owned infrastructure and low average utilization. Bitcasa's unlimited-plan collapse (below) is the cautionary case.
- R2's free egress matters for sync products with heavy re-download and multi-device patterns. Storage-heavy, rarely-read archival favors B2/Wasabi.
- Apple's 50GB at $0.99 and 200GB at $2.99 anchor consumer expectations at the low end. Undercutting on price is hard, so differentiation has to come from cross-platform support, privacy, or workflow.

### Gaps
- Could not verify iCloud+ 12TB price or Google One 10TB+ tiers from official pages (only affiliate blogs; figures conflict).
- No public data on average quota utilization for consumer storage plans. This is the key margin variable.
- Post-2025 Microsoft 365 Personal/Family US prices (after Copilot inclusion) not verified from Microsoft's pricing page.
- Proton standalone 2TB Drive price not confirmed.

## Willingness to switch: lock-in, bundling, migration tools, DMA

### Takeaway
Hard consumer switching data is thin. Evidence points to inertia: most users report no problems, value cross-device access, and face high data-transfer friction. Bundles (Apple One, M365, Google AI Pro) raise the cost of leaving. Regulators have forced some portability (Apple iCloud Photos to Google Photos transfer, and the reverse via the Data Transfer Initiative, tied to DMA). Portability tools are mostly built for big-to-big moves, not for small entrants.

### Cited Findings
- UK CMA (2016) cloud storage review: nearly nine in ten consumers who used cloud storage had not experienced problems. Consumers value access across devices and (sometimes) across operating systems. — [CMA cloud storage findings report](https://assets.publishing.service.gov.uk/media/57472953e5274a037500000d/cloud-storage-findings-report.pdf)
- Academic switching research (Chinese market survey, *Computers in Human Behavior* 2017): trust in the new provider, favourable social norms and perceived critical mass increase switching intention. A push-pull-mooring study (University of Malaya) frames switching as driven by dissatisfaction pushes, alternative pulls and switching-cost "moorings". — [Unpaywall/CHB 2017](https://unpaywall.org/10.1016%2Fj.chb.2016.11.039); [UM eprints](https://eprints.um.edu.my/46017)
- Lock-in mechanism: moving data requires downloading from the old provider and re-uploading, which is "very expensive and time-consuming". — [Jyväskylä thesis](https://jyx.jyu.fi/handle/123456789/46679)
- **Apple portability under DMA:** In March 2024 Apple said it would expand data portability. Users can request transfer of iCloud Photos to Google Photos (available in 240+ countries). The transfer fails partially if the destination runs out of space. It is **not available with Advanced Data Protection enabled**, for child accounts, or for Managed Apple Accounts. — [Apple Support 118257](https://support.apple.com/HT208514); [TechCrunch Mar 2024](https://techcrunch.com/2024/03/07/apple-will-make-it-easier-to-move-to-android-by-fall-2025/)
- The reverse direction (Google Photos to iCloud Photos) launched July 2024 via the Data Transfer Initiative. — [9to5Mac Jul 2024](https://9to5mac.com/2024/07/10/transfer-from-google-photos-to-icloud-photos/); [The Register](https://www.theregister.com/2024/07/11/apple_gogle_photo_cloud_interoperability/)
- Bundling evidence: Google attributes Google One growth to the AI tier. Google AI Pro now includes 5TB plus Gemini plus Home Premium. Apple bundled iCloud+ with Apple TV/Arcade (Sept 2026), and M365 Consumer growth comes from ARPU and Copilot. — see sources in sections above ([9to5Google](https://9to5google.com/2025/05/15/google-one-150-million/); [PhoneArena](https://www.phonearena.com/news/googles-20-ai-plan-just-got-a-huge-storage-jump-and-the-math-is-hard-to-ignore_id179425); [TheWrap](https://www.thewrap.com/industry-news/business/apple-earnings-q4-2026/))
- Amazon Drive shutdown shows the risk to users: non-media files were inaccessible after Dec 31 2023 and only photos/videos moved to Amazon Photos. — [PetaPixel](https://petapixel.com/2022/11/15/amazon-drive-is-shutting-down-at-the-end-of-2023-but-your-photos-are-safe); [AppleInsider](https://appleinsider.com/articles/23/11/16/amazon-drive-is-shutting-down-but-user-files-are-now-in-amazon-photos)

### Inferences
- Official migration tools today target Google Photos/iCloud Photos, not iCloud Drive files or small providers. A new entrant would need its own importer (e.g., read iCloud Drive via the local Mac/Windows sync folder, or via Google Takeout/Apple data download).
- On Apple devices, iCloud is deeply integrated (device backups, Messages, Photos, Desktop & Documents). A rival can realistically replace *Drive/file sync and photo archive*, not device backup. Positioning as "complement then replace" (e.g., offload large/old files to cut the iCloud tier) is more plausible than a full switch.
- Shutdown history (Amazon Drive, Bitcasa, Copy) feeds user distrust of small providers. Credible continuity guarantees (open formats, export, escrow like Ente's foundation approach) could reduce switching risk.

### Gaps
- No recent (2024–2026) quantitative consumer survey on cloud-storage churn or switching reasons was found.
- No evidence found of measurable DMA-driven switching volumes away from iCloud.
- CMA 2024–2025 cloud market investigation results relate to business IaaS, not consumers.

## Startups that tried to compete: failures and successes

### Takeaway
The failures cluster around **unlimited/free storage economics** (Bitcasa, Ubuntu One's "free storage wars", Copy's 5GB-plus-referrals) and **parent-company refocus** (Ubuntu One, Copy/Barracuda, Amazon Drive). The survivors grew via **privacy/E2EE positioning, lifetime deals, open source, and niche focus (photos)**, usually with small, capital-light funding: Proton is bootstrapped by Mail/VPN, Ente had about $320K friends-and-family plus a $100K Mozilla grant, and Internxt raised about €3.3M in 2025.

### Cited Findings
- **Bitcasa:** Exited consumer storage in 2016 and shut down completely in January 2017. Unlimited storage economics broke: one user storing 82TB cost about $3,000–$4,000/month. Investors pulled back as funding dried up while rivals raised far more. — [eWeek](https://www.eweek.com/storage/bitcasa-kills-cloud-storage-gives-users-30-days-to-clear-out/); [TechCrunch Apr 2016](https://techcrunch.com/2016/04/25/bitcasa-pulls-out-of-consumer-cloud-storage); [The Register Jan 2017](https://www.theregister.com/2017/01/06/bitcasa_crashes_out/); [SiliconANGLE](https://siliconangle.com/blog/2017/01/08/bitcasa-bites-dust-shuts-services/)
- **Copy.com (Barracuda):** Launched 2013 with 5GB free plus referral bonuses, and retired May 1, 2016. — [gHacks](https://www.ghacks.net/?p=118615); [Beebom](https://beebom.com/copy-com-alternatives)
- **Ubuntu One (Canonical):** File services shut in 2014 to focus on strategic priorities. CEO Jane Silber cited the "free storage wars". — [OMG Ubuntu](https://www.omgubuntu.co.uk/2014/04/three-alternatives-ubuntu-one); [Slashdot](https://news.slashdot.org/story/14/04/02/1355244/canonical-shutting-down-ubuntu-one-file-services)
- **Amazon Drive:** Announced 2022 and closed Dec 31 2023, to "fully focus" on Amazon Photos. App pulled Oct 31 2022 and uploads disabled Jan 31 2023. — [Android Central](https://www.androidcentral.com/apps-software/amazon-drive-deprecation); [Tom's Hardware](https://www.tomshardware.com/news/amazon-drive-discontinued-december-2023)
- **Ente (E2EE photos, open source):** Founded by ex-Google engineer Vishnu Mohandas. Funding is about $320K (2023, family/friends/founders) plus a $100K Mozilla grant (2024); no priced VC round was found. The App Store listing claims "over 165 million memories" protected, with 10GB free and backups in 3 locations. Open-source code allows self-hosting. Ente also launched "Ensu", a foundation intended to protect user data even if the company ceases to exist. — [FOSS United directory](https://fossunited.org/grants/directory/ente); [Ente App Store](https://apps.apple.com/app/id1542026904); [TechCrunch Apr 2025](https://techcrunch.com/2025/04/01/ente-wants-to-take-on-google-photos-with-its-privacy-first-photo-storage-service); [WebProNews](https://www.webpronews.com/entes-audacious-bet-building-a-privacy-first-photo-storage-empire-one-open-source-brick-at-a-time/) (the Ensu claim comes from a search extract only)
- **Proton Drive:** Grew inside the Proton suite (100M+ registered users across products). Proton Docs collaboration arrived in Drive in July 2024, Proton Sheets at end of 2025, and Proton Workspace in 2026, moving toward a privacy workspace. — [TechCrunch Jul 2024](https://techcrunch.com/2024/07/03/in-major-update-proton-adds-privacy-safe-document-collaboration-to-drive-its-freemium-e2ee-cloud-storage-service); [Proton Drive Q1 2026 recap](https://proton.me/da/blog/drive-2026-q1-recap); [European Purpose](https://europeanpurpose.com/news/proton-passes-100-million-users)
  - Proton's lifetime-account charity raffle raised $1.27M (2025), showing a community-driven marketing playbook. — [TechRadar](https://www.techradar.com/vpn/vpn-services/protons-lifetime-account-raffle-raises-usd1-27-million-for-digital-rights-advocates)
- **Internxt (Spain, E2EE):** Raised about €3.3M in 2025 (seedtable headline says $3.9M, an inconsistency) from Prosegur Tech Ventures, Angels Capital and Andorra Telecom, for international and enterprise expansion. — [Seedtable](https://seedtable.com/companies/internxt/funding-rounds/seed-2025-07)
- **Filen (Germany, E2EE):** 10GB free. Its January 2025 customer survey post cites a "steady influx of new users" but gives no numbers. — [Filen blog](https://blog.filen.io/filens-january-2025-customer-survey-results-a-deep-dive)
- **pCloud (Switzerland):** Lifetime plans are its signature acquisition lever, with 2TB lifetime list price raised to $499 (Sept 2026). — [AllAboutCookies](https://allaboutcookies.org/pcloud-review)
- **Sync.com (Canada):** E2EE, 2TB about $96/year, no lifetime plans. — [Gizmodo](https://gizmodo.com/best-cloud-storage/cheap)

### Inferences
- **Why failures happened:** (1) unlimited or very generous free storage against a heavy-tail of users (Bitcasa); (2) storage was a side business for a parent with other priorities (Canonical, Barracuda, Amazon); (3) free-tier wars by Google/Microsoft/Dropbox drove price to zero; (4) VC funding dried up before unit economics worked.
- **Why survivors survive:** capped quotas, paid-first or privacy-premium positioning, European/Swiss/Canadian jurisdiction as a trust signal, open-source clients for verifiability (Ente), suite bundling (Proton), and lifetime deals for upfront cash (pCloud). They are capital-light, and most are small.
- Trust and continuity are central. Shutdowns with 30-day notice periods (Bitcasa) create lasting reputational damage for the category.

### Gaps
- Upthere (acquired by Western Digital; believed shut down around 2019) and odrive outcomes were not found in sources this session. They need verification before inclusion.
- No reliable user or paying-customer counts for Filen, Internxt, Sync.com, pCloud, or Proton Drive specifically.
- No founder postmortems with detailed unit economics were retrieved beyond the Bitcasa anecdote.

## Recent funding (2024–2026): storage, personal data, AI memory

### Takeaway
Venture money in 2025–2026 flows heavily into **AI memory infrastructure** for developers and agents (Engram $98M, Graphon $35M, Mem0 $24M, Cognee $7.5M). Consumer "personal memory/data" startups raise small seed and pre-seed rounds (Memori $4.8M, Banza $1M). Consumer storage itself attracts little VC (Internxt €3.3M; Ente grants). Strategic M&A is moving toward AI-adjacent storage (Dropbox to acquire Tigris for $350M).

### Cited Findings
- **Engram:** Emerged from stealth June 2026 with $98M at a reported $600M post-money valuation, building a "learned memory layer" for AI. — [Dealroom Jun 25 2026](https://dealroom.co/news/135964-engram-emerges-from-stealth-with-98m-to-build-a-learned-memory-layer-for/)
- **Graphon Labs:** $35M Series A led by RRE Ventures (2026) for persistent memory for AI agents. — [The Next Web](https://thenextweb.com/news/graphon-labs-35m-series-a-ai-agent-memory)
- **Mem0:** $24M ($3.9M seed plus $20M Series A) from YC, Peak XV and Basis Set, Oct 2025. — [TechCrunch Oct 28 2025](https://techcrunch.com/2025/10/28/mem0-raises-24m-from-yc-peak-xv-and-basis-set-to-build-the-memory-layer-for-ai-apps)
- **Supermemory:** Backed by Google execs (Oct 2025). — [TechCrunch Oct 6 2025](https://techcrunch.com/2025/10/06/a-19-year-old-nabs-backing-from-google-execs-for-his-ai-memory-startup-supermemory/)
- **Cognee:** $7.5M seed (Feb 2026), Berlin. — [Dealroom](https://dealroom.co/news/125999-cognee-raises-7-5m-to-build-memory-layer-for-ai-agents/); [Cognee blog](https://www.cognee.ai/blog/cognee-news/cognee-raises-seven-million-five-hundred-thousand-dollars-seed)
- **Memories.ai:** $8M seed extension (June 2026), $16M total seed, visual/video memory. Samsung-backed. — [Dealroom](https://dealroom.co/news/135651-memories-ai-raises-8m-seed-extension-for-visual-memory-ai/); [TechCrunch Jul 2025](https://techcrunch.com/2025/07/24/samsung-backs-a-video-ai-startup-that-can-analyze-thousands-of-hours-of-footage)
- **Memori** (consumer personal memory profile across notes/docs/chats feeding ChatGPT/Claude/Gemini): $4.8M seed per Dealroom; date and investors unverified. — [Dealroom](https://app.dealroom.co/companies/memori_5)
- **Banza** ("personal AI twin", unifying personal data streams): $1M pre-seed led by Campus Fund. Coverage flags privacy and trust as a hurdle. — [Dealroom](https://dealroom.co/news/133448-banza-raises-1m-pre-seed-to-build-your-personal-ai-twin/)
- **Internxt:** about €3.3M (2025). — [Seedtable](https://seedtable.com/companies/internxt/funding-rounds/seed-2025-07)
- **Dropbox–Tigris Data:** $350M planned acquisition (announced Nov 2026 with Q3 results). — [Quartr](https://quartr.com/events/dropbox-inc-dbx-q3-2026_3edSLL1V)

### Inferences
- A pitch framed as "consumer storage" will struggle with VCs. Framing as "personal data layer / AI memory over your files" taps the active funding theme, but consumer-facing memory startups are still raising small rounds.
- Incumbents are adding AI to storage (Google AI Pro 5TB, iCloud+ AI tiers, Dropbox Dash/Tigris). An AI-over-your-files feature is table stakes, not a moat.

### Gaps
- No 2024–2026 VC round for a pure consumer sync/storage startup larger than a few million dollars was found.
- Ente, Filen and Proton Drive-specific funding in 2025–2026 not found (Proton is privately held and largely self-funded; not confirmed this session).

## Underserved segments

### Takeaway
Direct evidence is limited, but the data supports a few openings. Cross-OS households are underserved because Apple's tools are Apple-centric and portability tools exclude ADP users. Users who distrust Big Tech (the Proton/Ente/Filen/Internxt cohort, especially in Europe) are a proven niche. Heavy-storage users (creatives, families with photo libraries) face steep per-TB pricing above 2TB, and incumbents now attach large quotas to $20 AI bundles rather than cheap storage-only tiers.

### Cited Findings
- Consumers value access across devices and, for some, across operating systems. — [CMA cloud storage findings](https://assets.publishing.service.gov.uk/media/57472953e5274a037500000d/cloud-storage-findings-report.pdf)
- Apple's iCloud Photos export is unavailable with Advanced Data Protection enabled, for child accounts and for Managed Apple Accounts. Privacy-maximizing Apple users therefore have the worst portability. — [Apple Support](https://support.apple.com/HT208514)
- European shift toward privacy-first cloud storage, with a cluster of EU/Swiss E2EE providers (Proton, Filen, Internxt, pCloud). — [IO+](https://ioplus.nl/en/posts/how-europe-shifts-toward-privacy-first-cloud-storage); [Internxt European providers list](https://blog.internxt.com/european-cloud-storage-providers/)
- Above 2TB, retail pricing jumps: iCloud 6TB $29.99/month. Google moved its 5TB tier into the $19.99 AI Pro bundle. — [tech-insider](https://tech-insider.org/best-cloud-storage-google-icloud-dropbox-onedrive-proton-pcloud-2026/); [PhoneArena](https://www.phonearena.com/news/googles-20-ai-plan-just-got-a-huge-storage-jump-and-the-math-is-hard-to-ignore_id179425)
- Ente demonstrates traction for a photos-only E2EE niche (165M+ memories). Proton is expanding Drive into a privacy workspace. — [Ente App Store](https://apps.apple.com/app/id1542026904); [Proton Q1 2026](https://proton.me/da/blog/drive-2026-q1-recap)
- Dropbox's ARPU decline from mix shift toward the cheaper "Simple" plan indicates demand for low-cost tiers. — [Dropbox Q3 2026 10-Q](https://www.sec.gov/Archives/edgar/data/0001467623/000146762326000061/dbx-20260930.htm)

### Inferences
- **Mixed Apple/Windows/Android households:** iCloud for Windows and the lack of iCloud on Android leave a gap that Google/Microsoft fill only partially (and with their own lock-in). A neutral, cross-platform family vault with real Finder/Explorer/Android integration is a defensible wedge.
- **Creatives with large files:** need fast large-file sync, versioning and LAN sync. Dropbox serves them at about $139 ARPU, which shows willingness to pay but also that Dropbox owns this segment.
- **Developers:** may prefer BYO-storage (bring your own B2/R2/S3 bucket) models, which avoid the margin problem entirely. This is an inference; no data was found.
- **Families:** large shared photo libraries push past 2TB, where incumbents' pricing escalates. A "cheaper at 4–10TB" plan could work only with owned infrastructure given 2026 raw cost increases.
- **Privacy-focused users:** a proven but crowded niche (Proton, Ente, Filen, Internxt, Sync.com, pCloud). Differentiation would need to come from UX and Apple-grade integration.

### Gaps
- No quantitative survey on the size of mixed-OS households or their cloud pain points was found this session.
- No data on demand for BYO-storage sync among developers.
- No sourced data on creatives' storage spend beyond Dropbox ARPU.
