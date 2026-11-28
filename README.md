# Saihajpreet Singh

I'm a master's student in Data Science at the University of Michigan, Ann Arbor, where I teach weekly R labs for Applied Statistical Methods II. My work spans statistical inference, 3D computer vision, and multimodal learning.

[LinkedIn](https://www.linkedin.com/in/saihajpreet-singh-294067233/) · [Google Scholar](https://scholar.google.com/citations?user=s9rzTjUAAAAJ)

## Statistical modeling

**London measles — stochastic time-series modeling.** Compared school-calendar and Fourier models of seasonality using 730 weekly measles counts from London. Estimated the Fourier coefficients of a stochastic SEIR state-space model with iterated filtering, then evaluated both models with bootstrap particle filtering in JAX. The school-calendar model had the higher estimated likelihood. [Report](https://github.com/Saihaj-coder/STATS_531_London_Measles_POMP_Analysis/blob/main/report/blinded.pdf) · [Code](https://github.com/Saihaj-coder/STATS_531_London_Measles_POMP_Analysis)

**Austin micromobility — regression and statistical inference.** Modeled trip duration across 438,326 bike and scooter rides in R. Used distance-by-vehicle interactions to estimate how duration scaled with distance for each vehicle type and Fourier terms to capture daily travel patterns. Compared models using AIC, BIC, and held-out prediction error. Used HC3 standard errors for inference and Cook’s distance to identify influential rides. [Analysis and figures](https://github.com/Saihaj-coder/Austin_Micromobility_Statistical_Analysis/blob/main/report/REPORT.md) · [R code](https://github.com/Saihaj-coder/Austin_Micromobility_Statistical_Analysis/tree/main/R)

## Computer vision and machine learning

**All, At Once — multimodal 3D registration.** Built a pipeline to register photographs and architectural drawings of the Barcelona Pavilion in a common metric coordinate system. Recovered 80 camera poses and a sparse 3D point cloud with structure from motion (SfM) and bundle adjustment in COLMAP. Matched wall segments to register 2D plans, aligned the 3D reconstruction to the floor plan with a similarity transform, and estimated a perspective sketch’s viewpoint from 2D–3D landmark correspondences using OpenCV’s Perspective-n-Point (PnP) solver. [Explore the 3D viewer](https://saihaj-coder.github.io/ALL-AT-ONCE/) · [Code](https://github.com/Saihaj-coder/ALL-AT-ONCE)

**SignalPulse AI — agentic RAG for federal documents.** Built the Python ingestion pipeline and Neo4j knowledge graph for an agentic retrieval-augmented generation (RAG) system that answers questions about federal documents. Indexed passages with BGE embeddings and linked extracted entities to their source text. A LangGraph ReAct agent selects among vector search, full-text search, and graph traversal to generate answers with citations. [Architecture and code](https://github.com/Saihaj-coder/SignalPulse_AI)

**MuSiC — multitask vision-language modeling.** Developed a multitask vision-language model to classify sentiment and emotion jointly in English and Hindi–English memes. Paired CLIP image embeddings with transformer representations of text extracted by OCR and compared concatenation, cross-attention, and gated fusion. In the CLIP–BERT experiments, cross-attention achieved higher F1 scores than concatenation. [Experiments](https://github.com/Saihaj-coder/MuSiC)

## Publication

Chhavi Dhiman, **Saihajpreet Singh**, and Satyam Mohan. *Enhancing memes analysis with multi-task multimodal M²CLIP-SEmoNet architecture*. Signal Processing: Image Communication, 2026. [Paper](https://doi.org/10.1016/j.image.2026.117526)
