# IEEE/ACM novelty check: l_inf robustness vs realistic GPS spoofing in RL drone swarms (2022-2026)

Search date: 2026-11-19. Overlap axes used throughout: **(A)** learned RL/MARL UAV controller; **(B)** GPS spoofing/drift/ramp attack; **(C)** comparison against l_p-robust training (PGD-AT, SA-PPO-style smoothing, noise augmentation); **(D)** swarm 1-of-N compromise; **(E)** detectability measured (detection rate, time-to-detect).

## Which search methods worked, and the exact queries

### Takeaway
IEEE Xplore and the ACM DL could not be queried directly: both blocked automated access. All IEEE/ACM results below come from OpenAlex (filtered to the IEEE or ACM host organisation) and Crossref (filtered to IEEE, member 263), cross-checked with web search and arXiv full texts. So "not found" below means "not indexed by OpenAlex/Crossref under these queries". It does not mean "not in Xplore".

### Cited Findings
- **IEEE REST endpoint** (`POST https://ieeexplore.ieee.org/rest/search` with `{"queryText":"\"GPS spoofing\" AND \"reinforcement learning\" AND UAV","ranges":["2022_2026_Year"]}`, with browser UA and Referer headers) returned **HTTP 418** and an HTML shell. No results. — [IEEE Xplore REST](https://ieeexplore.ieee.org/rest/search)
- **IEEE search page** (`https://ieeexplore.ieee.org/search/searchresult.jsp?queryText=GPS%20spoofing%20reinforcement%20learning%20UAV`) returned **HTTP 418** with no result items. — [IEEE Xplore search](https://ieeexplore.ieee.org/search/searchresult.jsp?queryText=GPS%20spoofing%20reinforcement%20learning%20UAV)
- **WebSearch with `site:ieeexplore.ieee.org`** ("GPS spoofing reinforcement learning UAV swarm adversarial robustness") returned no Xplore pages, only arXiv preprints and lab pages. Those hits did surface the ARMOR, CurAd and Zongo et al. preprints. — [arXiv 2603.28900](https://arxiv.org/abs/2603.28900)
- **ACM DL** (`https://dl.acm.org/action/doSearch?AllField=GPS+spoofing+reinforcement+learning+drone`) returned **HTTP 403**. — [ACM DL search](https://dl.acm.org/action/doSearch?AllField=GPS+spoofing+reinforcement+learning+drone)
- **OpenAlex worked.** IEEE was filtered with `filter=from_publication_date:2022-01-01,primary_location.source.host_organization_lineage:P4310319808` and ACM with `...lineage:P4310319798`. Queries and IEEE hit counts:
  - "GPS spoofing reinforcement learning UAV" (187)
  - "adversarial multi-agent reinforcement learning UAV spoofing" (180)
  - "robust reinforcement learning GNSS" (714)
  - "state perturbation quadrotor reinforcement learning" (312)
  - "Byzantine UAV swarm reinforcement learning" (106)
  - "stealthy attack learning-enabled UAV" (192)
  - "anti-spoofing deep reinforcement learning UAV" (159)
  - "adversarial attack drone swarm reinforcement learning sensor" (260)
  - "robust multi-agent reinforcement learning UAV formation observation perturbation" (76)
  - "adversarial observation attack multi-agent reinforcement learning UAV swarm" (156)
  - "false data injection multi-agent reinforcement learning UAV" (201)
  - "adversarial training reinforcement learning quadrotor sensor attack" (82)
  - "GPS spoofing drone swarm formation attack detection" (56)
  - "SA-PPO state adversarial drone quadrotor robustness" (12)

  ACM queries and hit counts: "GPS spoofing reinforcement learning drone" (21), "adversarial attack reinforcement learning UAV" (101), "Byzantine drone swarm" (14), "drone swarm GPS spoofing" (20), "robust reinforcement learning sensor attack robot" (299). The top 12-15 of each were inspected by relevance. — [OpenAlex API](https://api.openalex.org/works)
- **Crossref worked** (`filter=member:263,from-pub-date:2022-01-01`). Queries: "GPS spoofing reinforcement learning UAV swarm", "adversarial robust reinforcement learning GNSS spoofing UAV", "Byzantine multi-agent reinforcement learning drone". It surfaced one paper OpenAlex had missed, ICPADS 2025 "GNSS Spoofing Defense Method for UAV Swarm Based on Consensus RL". — [Crossref API](https://api.crossref.org/works)

### Inferences
- OpenAlex's relevance ranking is not Xplore's ranking, and IEEE conference papers from late 2026 may not be indexed yet. Xplore itself should be checked by hand in a browser before submission.

### Gaps
- No direct IEEE Xplore or ACM DL result lists, because both blocked automated access. Boolean AND/OR syntax could not be tested on either engine.

## Closest IEEE/ACM-published works, with overlap ratings

### Takeaway
No IEEE/ACM paper found makes the study's contribution. The closest is Panda, Perrusquía & Guo (IEEE Trans. Reliability 2026). It trains a single UAV on PGD-style perturbations and tests on GNSS spoofing, the same "l_p training vs spoofing" question. It reports the opposite of H1: its policy does transfer. It has no swarm, no 1-of-N compromise and no measured detectability. ARMOR (ICRA 2026) is the closest on testbed (single drone, PPO, gym-pybullet-drones, GPS drift), but its baseline is RARL rather than l_inf defences, and it covers neither swarms nor detection.

### Cited Findings

**1. D. K. Panda, A. Perrusquía, W. Guo, "Curriculum-Adapted Robust Reinforcement Learning for UAV Deconfliction in Adversarial Environments," *IEEE Transactions on Reliability*, 2026. DOI 10.1109/TR.2026.3742597.**
Ratings: **A high · B high · C high · D none · E low**
- Trains a policy on "gradient-based adversarial observation perturbations of increasing intensity" with TD-error alignment, then evaluates it under "unseen fixed and dynamic GNSS spoofing attacks". It reports about 99-100% mission success under fixed spoofing, against 20-24% for the best robust baseline. — [DOI](https://doi.org/10.1109/tr.2026.3742597)
- The arXiv v3 full text describes the setup:
  - DDPG, a single UAV, dynamic 3D obstacles.
  - Baselines: action-robust RL, PR-MDP, NR-MDP, Meta-Adversarial RL, AutoLiRPA. No SA-PPO and no noise augmentation.
  - Attacks: a fixed pseudorange bias, and a dynamic "obstacle-luring" attack (8 m position bias, 2 m/s velocity bias, rate and acceleration caps).
  - The attacks are motivated as evading RAIM and GNSS-INS checks, but detection rates are not measured. There is no swarm or partial compromise.
  — [arXiv 2506.21129v3](https://arxiv.org/html/2506.21129v3)
- An earlier arXiv version was titled "Curriculum-Guided Antifragile RL for Secure UAV Deconfliction under Observation-Space Attacks". It reported results under both PGD and GPS spoofing. — [aitopics mirror](https://aitopics.org/doc/arxivorg:715E9457)

**2. P. Dash, E. Chan, N. P. Lawrence, K. Pattabiraman, "ARMOR: Attack-Resilient Reinforcement Learning Control for UAVs," *IEEE ICRA 2026*. DOI 10.1109/ICRA57385.2026.11696626.**
Ratings: **A high · B high · C medium · D none · E none**
- A model-free RL controller that uses a teacher-student robust latent representation against "adversarial sensor manipulation" such as GPS spoofing. It "reduces training cost by eliminating the need for iterative adversarial training". — [DOI](https://doi.org/10.1109/icra57385.2026.11696626)
- The arXiv full text gives the details:
  - A single quadcopter in gym-pybullet-drones (PyBullet), the same simulator as this study.
  - GPS drift bias of 1-20 m for up to 60 s, plus gyro, accelerometer, magnetometer and optical-flow attacks.
  - Baselines are RARL, HRP and plain PPO. There are no SA-PPO or PGD-AT baselines, no multi-UAV runs and no stealth or detector evaluation.
  - Mean success: ARMOR 88%, RARL 83%.
  — [arXiv 2506.22423](https://arxiv.org/html/2506.22423v1); acceptance confirmed by [UBC DSL blog](https://blogs.ubc.ca/dependablesystemslab/2026/01/31/armor-attack-resilient-reinforcement-learning-control-for-uavs/)

**3. J. H. Jung, M. Y. Hong, J. W. Yoon, "GPS Spoofing Attacks on Autonomous Navigation Systems for UAVs," *IEEE Access*, 2025. DOI 10.1109/ACCESS.2025.3620992.**
Ratings: **A high · B high · C none · D none · E medium**
- Builds a GPS-spoofing threat model against DRL-based UAV navigation. It "experimentally validates that DRL-based system can be disturbed under constrained input conditions", where the constraint comes from EKF sensor-fusion detection. No robust-training comparison. — [DOI](https://doi.org/10.1109/access.2025.3620992)

**4. J. Hu, M. Ammar, B. Hussain, J. Kim, I. Khan, "Reinforcement-Learning-Driven Integrated Detection and Mitigation of UAV GPS Spoofing Attacks," *IEEE Internet of Things Journal*, 2025. DOI 10.1109/JIOT.2025.3579307.**
Ratings: **A medium · B high · C none · D none · E medium**
- A DQN that detects spoofing and switches between GPS-based and vision-based navigation policies. Single UAV. — [DOI](https://doi.org/10.1109/jiot.2025.3579307)

**5. Z. Gu, H. Zhao, Y. Xue, S. Wang, "GNSS Spoofing Defense Method for UAV Swarm Based on Consensus Reinforcement Learning," *IEEE ICPADS 2025*. DOI 10.1109/ICPADS67057.2025.11322954.**
Ratings: **A medium · B high · C none · D medium · E low**
- The attacked swarm member uses neighbours' confidence and heading vectors through a consensus-RL MLP to correct its yaw. Evaluated across swarm sizes. Focuses on mitigation after detection, with no l_p comparison. — [DOI](https://doi.org/10.1109/icpads67057.2025.11322954)

**6. S. Bi, K. Li, S. Hu, W. Ni, C. Wang, X. Wang, "Detection and Mitigation of Position Spoofing Attacks on Cooperative UAV Swarm Formations," *IEEE TIFS*, 2023. DOI 10.1109/TIFS.2023.3341398.**
Ratings: **A none · B high · C none · D high · E high**
- Detects malicious UAVs in a swarm using SDR/SDP localisation feasibility from reported positions and pairwise distances. No learned controller. — [DOI](https://doi.org/10.1109/tifs.2023.3341398)

**7. X. Ma, T. Sun, M. Gao, "A Reinforcement-Learning-Enhanced Spoofing Algorithm for UAV With GPS/INS-Integrated Navigation," *IEEE TAES*, 2025. DOI 10.1109/TAES.2025.3545388.**
Ratings: **A low** (RL is the attacker, not the controller) **· B high · C none · D none · E high**
- Max-entropy RL generates covert spoofing positions, enforcing "stealth and stability constraints through chi-square distributed random variables" on a Kalman filter. This is a close analogue of the study's chi-square detector and its stealthy-ramp framing. — [DOI](https://doi.org/10.1109/taes.2025.3545388)

**8. W. Chen, Y. Dong, Z. Duan, "GPS Swarm Spoofing: Theoretical Analysis and Practical Solutions," *IEEE ICC 2025*. DOI 10.1109/ICC52391.2025.11161002.**
Ratings: **A none · B high · D medium · C/E none**
- Shows that precisely spoofing each receiver limits an attacker to at most 9 receivers at once in theory, and proposes approximate methods for spoofing more receivers. — [DOI](https://doi.org/10.1109/icc52391.2025.11161002)

**9. Y. Dang, A. Karakoç, R. Jäntti, "Graphic Neural Network based GPS Spoofing Detection for Cellular-Connected UAV Swarm," *IEEE VTC2023-Spring*. DOI 10.1109/VTC2023-Spring57618.2023.10200557.**
Ratings: **A none · B high · D medium · E high**
- A GNN compares the swarm's GPS topology with its communications topology. Over 90% detection accuracy with 10 UAVs. — [DOI](https://doi.org/10.1109/vtc2023-spring57618.2023.10200557)

**10. M. Bahrami, H. Jafarnejadsani, "Detection of Stealthy Adversaries for Networked Unmanned Aerial Vehicles," *IEEE ICUAS 2022*. DOI 10.1109/ICUAS54217.2022.9836208.**
Ratings: **A none · B low · D high · E high**
- Model-based centralised and decentralised observers detect zero-dynamics and covert attacks in UAV formation control. — [DOI](https://doi.org/10.1109/icuas54217.2022.9836208)

**11. A. Finn, M. Jia, Y. Li, J. Yuan, "Detecting Stealthy GPS Spoofing Attack Against UAVs Using Onboard Sensors," *IEEE INFOCOM Workshops 2024*. DOI 10.1109/INFOCOMWKSHPS61880.2024.10620818.**
Ratings: **A none · B high · E high**
- Collects a dataset of flights under stealthy spoofing and detects it with an ML model over 30 onboard-sensor features. — [DOI](https://doi.org/10.1109/infocomwkshps61880.2024.10620818)

**12. S. Li et al., "Robust Multi-Agent Reinforcement Learning by Mutual Information Regularization," *IEEE TNNLS*, 2025. DOI 10.1109/TNNLS.2025.3577259.**
Ratings: **A low** (generic MARL, not UAV) **· D high** (any subset of agents may be adversarial) **· B/C/E none**
- Robustness against "cooperative agents making unpredictable or worst-case adversarial actions", where "each agent may be perturbed or unperturbed". — [DOI](https://doi.org/10.1109/tnnls.2025.3577259)

**13. Y. Zhang, Y. Wang, B. Song, W. Wen, "Integrity-Monitored Deep Reinforcement Learning for Safe and Robust Autonomous Navigation," *IEEE ITSC 2025*. DOI 10.1109/ITSC60802.2025.11423028.**
Ratings: **A medium · B low · C low · E low**
- Uses GNSS-style integrity monitoring and "systematically biased Gaussian noise" augmentation "without adversarial training". A related JIOT 2025 paper (EIRM-RL, DOI 10.1109/JIOT.2025.3633765) works along the same line. — [DOI](https://doi.org/10.1109/itsc60802.2025.11423028); [EIRM-RL](https://doi.org/10.1109/jiot.2025.3633765)

**14. P. Dash, E. Chan, K. Pattabiraman, "SpecGuard: Specification Aware Recovery for Robotic Autonomous Vehicles from Physical Attacks," *ACM CCS 2024*. DOI 10.1145/3658644.3690210.**
Ratings: **A medium · B high · C low · D none · E low**
- Robust recovery control for robotic vehicles whose sensors are corrupted by physical attacks while they follow mission specifications. The OpenAlex abstract is truncated. That the recovery controller is DRL-based comes from memory and has not been checked here. — [DOI](https://doi.org/10.1145/3658644.3690210)

**15. ACM, other.**
- C. Hicks et al., "Canaries and Whistles: Resilient Drone Communication Networks with (or without) Deep Reinforcement Learning," *ACM AISec 2023*. MARL defence for a drone communications network with compromised drones (D medium, B none). — [DOI](https://doi.org/10.1145/3605764.3623986)
- SUB-PLAY, *ACM CCS 2024*. Adversarial policies against partially observed MARL (A low, D medium). — [DOI](https://doi.org/10.1145/3658644.3670293)

**Non-IEEE/ACM works that matter for novelty** (outside the search scope, but the closest found anywhere):
- Zongo, Fotiadis, Topcu, Wei, "Robust MARL for Small UAS Separation Assurance under GPS Degradation and Spoofing," arXiv 2603.28900 (2026), "submitted to the IEEE".
  - A shared-PPO MARL policy with a KL invariance regulariser between clean and perturbed policy outputs, which is SA-PPO-like.
  - The attack is a box-bounded sign-gradient R-contamination (60 m position, 2 m/s velocity). It is not a ramp or drift model.
  - All agents' rows are corrupted together; there is no 1-of-N study and no detector.
  - Ratings: A high · B medium · C medium · D low · E none.
  - **Most likely to appear on IEEE Xplore and partly overlap.**
  — [arXiv](https://arxiv.org/html/2603.28900v1)
- Panda & Guo, "Real-Time Bayesian Detection of Drift-Evasive GNSS Spoofing in RL-Based UAV Deconfliction" (Springer LNNS 2026; arXiv 2507.11173). Runs BOCPD on critic values to detect drift-evasive spoofing (A high · B high · E high · C/D none). — [DOI](https://doi.org/10.1007/978-3-032-23010-2_18); [arXiv](https://arxiv.org/abs/2507.11173)
- Panda & Guo, "Meta policy switching for resilient UAV navigation in adversarial airspace," *Information Sciences* 2026. Switches between robust and nominal policies under GNSS spoofing; the arXiv version tests PGD and GPS spoofing. — [DOI](https://doi.org/10.1016/j.ins.2026.124096)
- Park & Yoo, "Rigid-Covert GNSS Spoofing of UAV Swarms: A Structural Blind Spot, Its Detection Limit, and Absolute-Anchor Defenses," arXiv 2608.06885 (2026). Defines RigidShift, a common translation that is invisible to relative-geometry detectors. It derives a detection floor of 2γ/(1−t_s/T) and adds Byzantine-robust anchor fitting. No RL controller (A none · B high · D high · E high). It is the source of the study's "RigidShift-style" attack. — [DOI](https://doi.org/10.48550/arxiv.2608.06885)

### Inferences
- Per-axis coverage in IEEE/ACM work:
  - A+B: covered several times (CurAd TR 2026, ARMOR ICRA 2026, Access 2025, JIOT 2025).
  - A+B+C: covered once, by CurAd. Its positive finding (PGD-curriculum training transfers to spoofing) runs against the study's H1, so the study must cite and discuss it. Possible explanations are the different defence types, DDPG vs PPO, fixed-bias vs ramp attacks, and navigation vs hover tasks.
  - B+D+E: covered by non-RL swarm-detection papers (TIFS 2023, VTC 2023, ICUAS 2022).
- **No IEEE/ACM paper found combines all five axes.** None has a parameter-shared MARL drone swarm, standard l_inf defences (PGD-AT, SA-PPO-style KL, noise) benchmarked against rate-limited ramp, common-shift and Byzantine-neighbour spoofing, 1-of-N vs all-N compromise, and damage reported alongside chi-square detection rate and time-to-detect.
- The study's distinctive contribution is the joint damage-vs-detectability analysis (H3) and the 1-of-N swarm propagation (H2) set against l_inf defences. Its "l_inf defences vs spoofing" question (H1) is not new on its own, given CurAd. It should be framed as a test of whether CurAd-style transfer survives in swarms and under ramps.
- Concurrent-work risk: Zongo et al. (submitted to IEEE) and the Panda/Guo line. Either could reach Xplore with a swarm extension.

### Gaps
- Direct Xplore and ACM DL result lists could not be obtained (HTTP 418/403). Recent conference papers (ICRA/IROS/CDC 2026 late additions, DASC 2026, GLOBECOM 2026) may be missing from OpenAlex.
- The CurAd full text was read only up to character 100,000 of 205,000. Any appendix baselines past that point (for example, an SA-PPO variant) were not checked.
- That SpecGuard's recovery controller is DRL-based was not confirmed from source.
- ION/PLANS proceedings are not IEEE or ACM-hosted in OpenAlex. They were not searched.

## Does anything already make the same contribution?

### Takeaway
No. As of 2026-11-19, no IEEE- or ACM-published work found combines all five elements. Two closely related single-UAV papers exist (CurAd in IEEE TR 2026, ARMOR at ICRA 2026), and one MARL preprint submitted to IEEE (Zongo et al. 2026) is close. The study should cite all three and position itself against CurAd's opposing transfer result.

### Cited Findings
- CurAd: single UAV, PGD-curriculum vs GNSS spoofing, no swarm, detection not measured. — [arXiv 2506.21129v3](https://arxiv.org/html/2506.21129v3); [IEEE DOI](https://doi.org/10.1109/tr.2026.3742597)
- ARMOR: single quadrotor in gym-pybullet-drones, GPS drift 1-20 m, RARL baseline, no detector. — [arXiv 2506.22423](https://arxiv.org/html/2506.22423v1)
- Zongo et al.: shared-PPO MARL with a KL regulariser, box-bounded corruption of all agents, no detector, not yet IEEE-published. — [arXiv 2603.28900](https://arxiv.org/html/2603.28900v1)

### Inferences
- Rating summary for the three closest (A/B/C/D/E):
  - CurAd: H/H/H/none/L
  - ARMOR: H/H/M/none/none
  - Zongo et al.: H/M/M/L/none
- No single work rates high on D and E together with A and C.

### Gaps
- "Not found" is limited by indirect access (OpenAlex/Crossref only). A manual Xplore browser search is recommended. Suggested Xplore queries: `("GPS spoofing" OR "GNSS spoofing") AND ("reinforcement learning") AND (swarm OR "multi-agent")`, and an author search on Panda/Guo, Dash/Pattabiraman and Zongo/Wei/Topcu for 2026 additions.
