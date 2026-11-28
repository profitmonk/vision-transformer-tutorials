# AI-Native and Semantic-Search Features in Cloud Storage and Personal-Data Products (as of Nov 2026)

Method note: about 14 searches. Direct page fetches were blocked by the session's network allowlist (computerworld.com and geekwire.com did not resolve), so many findings rely on search-result snippets and secondary or aggregator sources. Each finding below says how reliable its source is. Items marked "[training knowledge, unverified]" come from background knowledge and were not confirmed in this session.

## 1. Incumbent AI features: Dropbox, Google Drive, Microsoft, Apple, Box (search, Q&A, summarization, pricing, consumer vs enterprise)

### Takeaway
All five incumbents now ship AI search, Q&A and summarization over files, but nearly all of it is gated behind paid tiers. The deepest features are enterprise-first: Dropbox Dash, Box AI Units and Microsoft 365 Copilot for business. Google (AI Pro, $19.99/mo) and Microsoft (Copilot bundled into M365 Personal/Family at a $3/mo price rise) are the main consumer routes. Apple is the only one whose core model is an on-device semantic index plus Private Cloud Compute, and it is the least mature.

### Cited Findings
**Dropbox Dash / Dropbox AI**
- When Dropbox announced Dash for download, it said "It'll be a separate product and separate subscription" and gave no pricing or target audience at the time — [Computerworld](https://www.computerworld.com/article/4046233/dropbox-to-offer-its-genai-service-dash-for-download.html) (search snippet only; page fetch blocked)
- Third-party pricing lists two team tiers: Dash for Teams at $15/user/mo yearly ($19 monthly), covering up to 100 users, and Dash for Business at $35/user/mo yearly, which adds a company directory. Existing Dropbox Standard/Advanced/Business/Business Plus customers reportedly get 50% off — [insearch.ai](https://insearch.ai/dropbox-dash-pricing); [insearch.ai Dash vs Glean](https://insearch.ai/blog/dropbox-dash-vs-glean); [TrustRadius](https://www.trustradius.com/products/dropbox-dash/pricing). These are aggregators, not Dropbox's own pricing page.
- One review says the free individual tier that existed in 2025 is gone and new users get a 30-day trial. Another listing says no trial exists. The sources conflict — [insearch.ai](https://insearch.ai/dropbox-dash-pricing); [TrustRadius](https://www.trustradius.com/products/dropbox-dash/pricing)
- Older figure: $30/user/mo cited for the business tier at its 2024 broad launch (outdated) — [KoalaGains](https://koalagains.com/stocks/NASDAQ/DBX/future-performance)
- Dash searches across connected apps (Drive, Slack, Notion, local files) and, per one G2 reviewer, inside video, image and audio content — [G2 Dash reviews](https://www.g2.com/products/dropbox-dash/reviews)
- Dropbox's official remote MCP server entered beta on March 18, 2026 (per a vendor guide) — [context-link.ai](https://www.context-link.ai/blog/chatgpt-connectors) / [kansei-link](https://kansei-link.com/en/insights/cloud-storage-saas-aeo-2026) (secondary)

**Google Drive + Gemini**
- Google's Drive help says personal accounts get Gemini in Drive through Google AI Plus, Pro or Ultra, and that features vary by plan — [Google Drive Help](https://support.google.com/drive/answer/13952129?hl=en)
- AI Pro includes "Google Drive: AI Overviews, Ask Gemini in Drive" — [9to5Google, Apr 2026](https://9to5google.com/2026/04/11/google-ai-pro-ultra-features/). Google says Pro members get full access to Gemini in Docs, Drive, Slides and Sheets — [Google One](https://one.google.com/about/articles/3-ways-to-use-google-ai-plans/)
- Pro costs $19.99/mo with 5 TB and Plus $4.99/mo with 400 GB (Oct 2026). "Google One AI Premium" is no longer listed — [eesel.ai](https://www.eesel.ai/blog/google-drive-ai); [thedrive.ai](https://thedrive.ai/blog/google-drive-pricing)
- One third-party guide claims Plus mostly covers Gmail proofreading and not in-Drive AI. This conflicts with Google's help page, which lists Plus as eligible — [eesel.ai](https://www.eesel.ai/blog/google-drive-ai) vs [Google Drive Help](https://support.google.com/drive/answer/13952129?hl=en)
- Gemini can suggest folders for loose files in My Drive and move the ones you approve, but it does not rename files — [Peony blog](https://www.peony.ink/blog/top-10-google-drive-alternatives) (competitor blog)
- NotebookLM is Google's separate "Q&A over your sources" product — [Wikipedia](https://en.wikipedia.org/wiki/NotebookLM)

**Microsoft OneDrive / Microsoft 365 Copilot**
- Jan 16, 2025: Copilot was bundled into consumer M365 Personal and Family, and US prices rose $3/mo (Personal went from $6.99 to $9.99), the first increase in about 12 years. Subscribers get monthly AI credits for Copilot in Word, Excel, PowerPoint, Outlook and OneNote — [Microsoft Copilot blog](https://www.microsoft.com/en-us/copilot/blog/2025/01/16/copilot-is-now-included-in-microsoft-365-personal-and-family/); [CNBC](https://www.cnbc.com/2025/01/16/microsoft-raises-price-of-consumer-microsoft-365-first-time-since-2013.html)
- "Classic" plans keep the old price without Copilot — [Maginative](https://www.maginative.com/article/microsoft-bundles-copilot-ai-into-consumer-microsoft-365-marks-first-price-increase-in-12-years/)
- Microsoft 365 Premium ($19.99/mo) bundles fuller Copilot features, desktop Office and 1 TB of OneDrive — [WindowsForum](https://windowsforum.com/threads/microsoft-365-copilot-included-ai-credits-pro-plans-and-price-shifts.382400/) (forum; verify). A reported July 2026 base-price rise is unverified.

**Apple Intelligence**
- At WWDC24, Apple described Siri gaining personal context: private search and reasoning over on-device information, plus semantic search — [Apple Developer WWDC24](https://developer.apple.com/videos/play/wwdc2024/10133/)
- WWDC26: apps can index entities into the Spotlight semantic index with `indexAppEntities` so Siri can find them by meaning — [Apple Developer WWDC26](https://developer.apple.com/videos/play/wwdc2026/343/)
- Personal context searches the on-device Spotlight index, though completing a task may need a server — [WhistleOut](https://www.whistleout.com/CellPhones/Guides/siri-personal-context)
- Secondary blogs report that the iOS 26.4 rebuilt Siri uses Google Gemini models for complex or world-knowledge reasoning, while personal context stays on-device or in Private Cloud Compute — [DigitalApplied](https://www.digitalapplied.com/blog/apple-siri-2026-gemini-powered-context-aware-ai); [n1n.ai](https://explore.n1n.ai/blog/apple-siri-ai-evolution-google-gemini-integration-2026-06-09) (low-authority; no Apple primary source found)
- Commentary (Jul 2026) asks whether Apple will deliver "truly personal AI", which suggests it is still seen as incomplete — [Doc Searls](https://doc.searls.com/2026/07/07/will-apple-give-us-truly-personal-ai/)
- Apple researches homomorphic encryption for private server-side lookups (e.g. Enhanced Visual Search) — [Apple ML Research](https://machinelearning.apple.com/research/homomorphic-encryption)

**Box AI**
- Business and Business Plus must buy AI Units to use the Box AI APIs. AI Units are sold as one-time or recurring SKUs — [Box docs](https://docs.box.com/en/box-ai/box-ai-features-in-business-plans); [Box support](https://support.box.com/hc/en-us/articles/45612941554835)
- Included units: Enterprise 1,000, Enterprise Plus 2,000, Enterprise Advanced 20,000. Monthly units reset and don't roll over, and paid AI features block at the cap — [Box support](https://support.box.com/hc/en-us/articles/45612941554835-Expanded-AI-API-Access-and-AI-Units-for-Business-Business-Plus-and-Enterprise-Plans); [Box docs, AI Units](https://docs.box.com/en/box-ai/understanding-ai-units-in-box)
- AI Studio (custom agents) is in Enterprise Advanced, with pricing by quote — [Box support](https://support.box.com/hc/en-us/articles/45612941554835-Expanded-AI-API-Access-and-AI-Units-for-Business-Business-Plus-and-Enterprise-Plans)
- Box offers an official MCP server — [kansei-link](https://kansei-link.com/en/insights/cloud-storage-saas-aeo-2026) (secondary)

### Inferences
- Consumer AI over personal files exists mainly in Google (AI Pro, $20/mo) and Microsoft (Copilot credits in M365 Personal/Family). Dropbox and Box have pointed their AI at teams and enterprises. Dropbox's consumer AI story is weak, since Dash is a separate team subscription.
- Pricing is moving to metered credits or units (Microsoft AI credits, Box AI Units), which adds friction for consumers.
- Every incumbent's AI works mainly over its own silo. Dash and Glean are the exceptions, being built for cross-app search, and both are enterprise.

### Gaps
- Dropbox's official current Dash pricing page and any consumer Dash availability could not be fetched. Third-party sources conflict.
- No primary Apple source confirmed the iOS 26.4 Siri/Gemini details or which file types the semantic index covers (e.g. iCloud Drive documents vs messages and mail).
- The scope of Copilot's OneDrive-specific features for consumers (e.g. "ask about this file" or summarizing files in OneDrive) was not confirmed in this session.
- Microsoft 365 Copilot business pricing ($30/user/mo historically, [training knowledge, unverified]) was not re-verified for 2026.

## 2. Reception: quality, usefulness, privacy concerns

### Takeaway
Reception is lukewarm and thinly documented. Users like natural-language "find the file I'm describing," but complain about inaccurate summaries, too much AI, credit-based pricing and forced price rises. Privacy backlash has been strongest for always-on capture (Windows Recall) rather than for file Q&A.

### Cited Findings
- G2 users praise Dash's ease of use and search. One review is titled "Powerful Search, But Too Much AI for Simple Needs." A competitor notes limited filtering for large result sets — [G2](https://www.g2.com/products/dropbox-dash/reviews); [thedrive.ai comparison](https://thedrive.ai/blog/google-drive-vs-onedrive-vs-dropbox-comparison)
- Gemini in Drive is credited with natural-language file finding, but one comparison noted inaccurate summarization in some tests — [Peony](https://www.peony.ink/blog/top-10-google-drive-alternatives); [trakkr.ai](https://trakkr.ai/ai-analysis/google-drive-vs-dropbox-ai-analysis) (vendor or competitor sources)
- Forum discussion questions whether bundled Copilot is "worth the premium" given forced price rises — [WindowsForum](https://windowsforum.com/threads/microsoft-365-copilot-price-hike-is-ai-worth-the-premium.382397/)
- **Windows Recall:** opt-in rollout to Copilot+ PCs began April 2025 after delays and a security redesign (Windows Hello gating, protected storage, filters). A security researcher's tool could extract captured data. Signal, Brave and AdGuard added anti-Recall blocks. Penn IT urged admins to disable it. Reporting from early 2026 says passwords and card numbers still leak into snapshots — [Wikipedia](https://en.wikipedia.org/wiki/Windows_Recall); [GeekWire 2026](https://www.geekwire.com/2026/one-year-after-its-rocky-launch-microsofts-windows-recall-still-raises-security-red-flags/) (snippet only); [CloudsPress](https://www.cloudspress.com/microsoft-updated-recall-after-privacy-backlash-heres-what-actually-changed/)
- Some users found Recall helpful for getting back to recent work — [WindowsForum](https://windowsforum.com/news/microsoft-recall-after-2024-opt-in-usefulness-vs-sensitive-info-gaps.419173/)

### Inferences
- The usefulness bar is "find it faster than folder browsing." Summaries and Q&A are seen as nice-to-have and error-prone.
- Users tolerate AI over files they already store in the cloud, but reject continuous capture. A personal cloud should index deliberately stored data, not surveil.

### Gaps
- No rigorous independent benchmark of retrieval quality across Drive, Dash, OneDrive and Apple was found.
- No hands-on reviews from The Verge, Ars Technica or similar of 2026 Drive/Dash AI search were retrieved, because fetches were blocked and searches returned mostly SEO content.
- No survey data on consumer privacy attitudes toward server-side AI over personal files was found.

## 3. Startups: personal search, memory and knowledge (pivots, acquisitions, shutdowns)

### Takeaway
The "remember everything" category consolidated fast. Rewind became Limitless, which Meta acquired in Dec 2025, ending pendant sales. Money flowed to workplace-oriented tools instead: Granola (meeting notes, $1.5B valuation), Glean (enterprise search, $7.2B) and Notion (AI bundled only into its $20/user Business tier). Standalone consumer memory and search products have struggled to sustain themselves.

### Cited Findings
- Meta acquired Limitless (formerly Rewind) around Dec 5, 2025. The team joins Meta to build AI wearables. Pendant sales to new customers stopped, and existing users got free Unlimited for at least a year — [TechInformed](https://techinformed.com/meta-acquires-limitless-pendant-users-moved-to-free-unlimited-plan/); [MLQ](https://mlq.ai/news/meta-acquires-ai-wearables-startup-limitless-ending-sales-of-pendant-device/)
- One source says Rewind's Mac screen capture was also shut down and support restricted by region (single source, uncorroborated) — [YesPress](https://yespress.io/products/limitless)
- Humane AI Pin is cited as an adjacent failed AI wearable — [VentureCapitalTracker](https://venturecapitaltracker.com/startup/limitless)
- Granola raised a $43M Series B at a $250M valuation in May 2025, then a $125M Series C led by Index at $1.5B. The Series C date is disputed (Jun 2025 vs Mar 2026). It is shifting toward enterprise ("Spaces," team context) — [TechCrunch](https://techcrunch.com/2025/05/14/ai-note-taking-app-granola-raises-43m-at-250m-valuation-launches-collaborative-features/); [Reworked](https://www.reworked.co/digital-workplace/granola-raises-125m-launches-enterprise-context-tools/); [Tracxn](https://tracxn.com/d/companies/granola/__20Jmr-YEndDiNQ5Kx3GcTFiYnHr6bnFCf_X_nMg5ay8)
- Glean raised a $150M Series F at $7.2B in June 2025 (up from $4.6B in Sep 2024). Reported ARR: $200M in Dec 2025, $300M in May 2026 (sources vary) — [CNBC](https://www.cnbc.com/2025/06/10/glean-gen-ai-search-startup-raises-150-million-at-7-billion-value.html); [Getlatka](https://getlatka.com/companies/glean.com)
- Notion stopped selling its $10 AI add-on to new customers on May 13, 2025. AI is now included only in Business ($20/member/mo annually) and Enterprise, with Free and Plus limited to a trial — [Engadget](https://www.engadget.com/ai/notion-ai-can-transcribe-conversations-and-write-reports-but-itll-cost-you-130018464.html); [Notion pricing](https://www.notion.com/pricing/ai); [CloudZero](https://www.cloudzero.com/blog/notion-ai-pricing)
- Windows Recall is Microsoft's OS-level version of Rewind-style memory (see section 2) — [Wikipedia](https://en.wikipedia.org/wiki/Windows_Recall)

### Inferences
- The likely exits for personal memory and search startups are acquisition by platforms (Meta/Limitless) or moving upmarket to teams (Granola, Notion). There is a durable consumer-pricing gap.
- Platforms (Apple, Microsoft Recall, Google) absorbing personal-memory features squeezes standalone consumer apps.

### Gaps
- No results on 2025–2026 status of Mem (Mem 2.0), Reflect, or Fabric. Not confirmed whether they pivoted, were acquired or are still independent.
- Not covered: local-first semantic tools (e.g. Khoj, Obsidian AI plugins, Raycast/Sourcegraph-style local indexers, Screenpipe). Their traction is unknown.

## 4. Exposing personal storage to AI assistants via MCP and APIs

### Takeaway
This ecosystem is now mainstream. ChatGPT has Google Drive, SharePoint, Dropbox and Box connectors (now "apps"). Dropbox (beta Mar 2026) and Box have official remote MCP servers. Third parties offer multi-provider MCP bridges. Connectors are mostly live fetch or search rather than continuous sync, and they are plan-gated.

### Cited Findings
- OpenAI release notes list Google Drive, SharePoint, Dropbox and Box as supported connectors (beta-era note) — [OpenAI ChatGPT Business release notes](https://help.openai.com/en/articles/11391654-chatgpt-business-release-notes)
- In 2026, connectors were renamed "apps" and ship inside plugins in a Plugin Directory. In March 2026, Google's file apps were unified under one Google Drive app — [context-link.ai](https://www.context-link.ai/blog/chatgpt-connectors) (secondary)
- Enterprise connectors do not provide continuous real-time sync with Drive — [fast.io](https://fast.io/resources/chatgpt-enterprise-connectors/) (vendor)
- Dropbox's official remote MCP server entered beta Mar 18, 2026, and Box has an official MCP server — [kansei-link](https://kansei-link.com/en/insights/cloud-storage-saas-aeo-2026); [context-link.ai](https://www.context-link.ai/blog/chatgpt-connectors)
- Third-party "The Drive AI" offers an MCP server spanning Google Drive, OneDrive and Dropbox for Claude and ChatGPT — [thedrive.ai/mcp](https://thedrive.ai/mcp)
- Plan gating for Dropbox and Box connectors in ChatGPT is reported inconsistently: Business and up vs available on lower plans — [justinmckelvey.com](https://justinmckelvey.com/blog/chatgpt-connectors); [coupler.io](https://blog.coupler.io/best-chatgpt-connectors/)
- Observed in this research environment: a Google Drive MCP connector exposing search_files, read_file_content, create_file, share_file and similar tools is available to Claude (direct observation of tool list; not a published source).

### Inferences
- File storage is becoming a back end for third-party assistants. The storage provider risks being commoditized into a "dumb pipe" while the assistant owns the user relationship. That is an opening for an AI-native personal cloud designed MCP-first.
- Connectors search one provider at a time, so a cross-provider unified index for assistants remains open territory, served today only by small third parties.

### Gaps
- Anthropic's official documentation on Claude's Drive and other storage connectors was not retrieved.
- No reliable data on how many consumers actually use these connectors.
- No info on whether Google or Microsoft ship official MCP servers for consumer Drive or OneDrive.

## 5. Privacy tension: E2EE vs server-side AI; E2EE providers with on-device AI

### Takeaway
Server-side AI (Gemini, Copilot, Dash, Box) requires the provider to read file contents, which is incompatible with zero-knowledge E2EE. The E2EE workarounds are: (a) fully on-device indexing with E2EE-synced indexes (Ente Photos' Magic Search, a strong proof point), (b) server inference with no-log promises (Proton Lumo), and (c) confidential or attested cloud compute (Apple PCC) and homomorphic lookups. No E2EE provider yet offers mature on-device semantic search and Q&A over general documents.

### Cited Findings
- Ente Magic Search uses CLIP on-device. Ente says its servers cannot see photo contents or queries, ML-derived indexes sync across devices E2EE, and search works offline. It is off by default, requires downloading originals for indexing, and is not available on web. Generally available since Nov 2024 (older item) — [Ente Magic Search help](https://help.ente.io/photos/features/search-and-discovery/magic-search); [Ente ML help](https://help.ente.io/photos/features/machine-learning); [Ente "Machine learning is live"](https://community.ente.io/blog/machine-learning); [Ente CLIP/GGML blog](https://ente.io/blog/image-search-with-clip-ggml)
- Proton launched Lumo (July 2025), a zero-log AI assistant with encrypted chats — [gHacks](https://www.ghacks.net/2025/07/23/proton-launches-a-privacy-friendly-ai-called-lumo/)
- Lumo's past-chat search uses an encrypted index stored on the device and is off by default — [Proton support](https://proton.me/support/search-past-chats-and-projects)
- Lumo can work with Proton Drive files, but inference runs on Proton servers (not on-device), web search goes to external engines, and there is no API — [FelloAI Lumo review](https://felloai.com/lumo-ai-review/)
- Proton community requests include "full zero-knowledge semantic search with TEE." This is a proposal, not shipped — [Proton UserVoice](https://protonmail.uservoice.com/forums/932842-proton-calendar/filters/hot?page=15)
- Apple's approach is on-device semantic index plus Private Cloud Compute, with homomorphic encryption research for private server lookups — [Apple Developer WWDC24](https://developer.apple.com/videos/play/wwdc2024/10133/); [Apple ML Research](https://machinelearning.apple.com/research/homomorphic-encryption)
- Recall shows on-device does not automatically mean safe: a local database of snapshots was extractable, which prompted encryption and Hello gating — [Wikipedia](https://en.wikipedia.org/wiki/Windows_Recall)

### Inferences
- Ente shows that "E2EE storage + on-device embeddings + E2EE-synced index" is feasible and acceptable to users for photos. Extending it to documents (text embeddings plus a small local LLM for Q&A) is an obvious unoccupied niche.
- The main costs of on-device indexing are bandwidth, battery and compute on first index, and the need for an app rather than web. Tolerable freshness and a weaker model are the trade-offs.

### Gaps
- No confirmed info on Proton Drive having its own semantic file search (one 2023 claim was unreliable and contradicts Lumo's 2025 launch date).
- Tresorit, Sync.com, pCloud, Filen, MEGA and Internxt AI features were not researched.
- No independent audit of Ente's or Lumo's privacy claims was found.

## 6. Remaining gaps an AI-native personal cloud could fill

### Takeaway
Clear openings: (1) cross-provider semantic search for consumers (Dash/Glean do this only for teams), (2) privacy-preserving or E2EE semantic search and Q&A over documents, not just photos, (3) affordable consumer pricing not tied to $20/mo bundles or metered credits, (4) an MCP-first personal data layer so any assistant can query one's files under user-controlled permissions, and (5) memory built from deliberately stored data rather than surveillance-style capture.

### Cited Findings
- Cross-app search is enterprise-priced: Dash $15–35/user/mo, Glean an enterprise product at a $7.2B valuation — [insearch.ai](https://insearch.ai/blog/dropbox-dash-vs-glean); [CNBC](https://www.cnbc.com/2025/06/10/glean-gen-ai-search-startup-raises-150-million-at-7-billion-value.html)
- Consumer AI over files is bundled at about $20/mo (Google AI Pro, M365 Premium) or rationed via credits (M365 Personal/Family, Box AI Units) — [9to5Google](https://9to5google.com/2026/04/11/google-ai-pro-ultra-features/); [Microsoft](https://www.microsoft.com/en-us/copilot/blog/2025/01/16/copilot-is-now-included-in-microsoft-365-personal-and-family/); [Box docs](https://docs.box.com/en/box-ai/understanding-ai-units-in-box)
- Notion moved AI out of reach of Free and Plus users — [Engadget](https://www.engadget.com/ai/notion-ai-can-transcribe-conversations-and-write-reports-but-itll-cost-you-130018464.html)
- E2EE on-device semantic search exists for photos (Ente), but Proton's AI is server-side — [Ente](https://help.ente.io/photos/features/search-and-discovery/magic-search); [FelloAI](https://felloai.com/lumo-ai-review/)
- Connectors are not continuous sync and are per-provider — [fast.io](https://fast.io/resources/chatgpt-enterprise-connectors/)
- Consumer memory startups were acquired or exited (Limitless to Meta) — [TechInformed](https://techinformed.com/meta-acquires-limitless-pendant-users-moved-to-free-unlimited-plan/)
- Gemini in Drive organizes but does not rename files, and summaries are sometimes inaccurate — [Peony](https://www.peony.ink/blog/top-10-google-drive-alternatives); [trakkr.ai](https://trakkr.ai/ai-analysis/google-drive-vs-dropbox-ai-analysis)

### Inferences
- The strongest wedge is probably local-first or E2EE indexing that spans storage the user already has (Drive, Dropbox, OneDrive, iCloud, local disk), exposed via MCP to whichever assistant they use, at a consumer price. It avoids competing on raw storage, where incumbents win on price and bundles.
- Risks: platforms keep moving down-market (Apple's on-device index, Google's cheaper Plus tier), the consumer category has a history of failures (Rewind/Limitless, Humane), and provider APIs or rate limits constrain cross-provider indexing.

### Gaps
- No market-size or willingness-to-pay data for consumer cross-provider AI search was found.
- Local-first MCP semantic-search tools (open-source indexers) were not surveyed, so their adoption is unknown.
