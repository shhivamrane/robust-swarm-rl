# Direct overlap and novelty: l_inf robustness vs realistic GPS spoofing for learned drone swarms (as of Nov 2026)

Search budget: about 15 tool calls (web search plus arXiv abstract and HTML fetches). I did not query Google Scholar, Semantic Scholar or IEEE Xplore directly. Coverage is therefore "not found in a web and arXiv search", which is not the same as "does not exist".

Overlap dimensions used in the ratings:
(A) learned RL/MARL drone controller; (B) GPS-spoofing-style attack (rate-limited, ramp or drift); (C) comparison against l_p-robust training (PGD-AT, SA-PPO, noise); (D) swarm 1-of-N compromise; (E) detectability (detector, detection rate, time-to-detect).

## Q1. Which existing papers and repos are closest, and how much do they overlap?

### Takeaway
No paper found combines all five dimensions. The two closest works each cover about two or three of them. ARMOR (ICRA 2026) covers a single PyBullet quadrotor RL controller under GPS drift and stealthy ramp attacks, but it has no swarm, no l_inf baselines and no detection metrics. Zongo et al. (2026) covers MARL under GPS spoofing, but its attack is an i.i.d. sign-gradient perturbation, it uses no l_inf baselines and no rate-limited drift, it does not study 1-of-N, and it has no detection. The study's specific contribution is a controlled comparison of l_inf defences against rate-limited GPS spoofing in a learned swarm, with 1-of-N vs all-N compromise and damage paired with detectability. As far as this search can tell, nobody has made that contribution.

### Cited Findings

**1. ARMOR: Robust RL-based Control for UAVs under Physical Attacks** (Dash, Chan, Lawrence, Pattabiraman; arXiv 2506.22423, v1 Jun 2025, v2 Aug 2026; "Published at ICRA'2026") — [arXiv abs](https://arxiv.org/abs/2506.22423), [HTML](https://arxiv.org/html/2506.22423)
- Model-free RL UAV controller. A teacher encoder trained with privileged attack information produces latent states, and a student encoder learns to approximate them from sensor history. The paper claims it "reduces training cost by eliminating the need for iterative adversarial training." — [arXiv abs](https://arxiv.org/abs/2506.22423)
- Simulator: gym-pybullet-drones, single quadcopter. Attacks are injected with the RAVAGE tool. — [HTML](https://arxiv.org/html/2506.22423)
- Attacks: GPS drift (1-20 mm, up to 60 s), gyro, accelerometer, magnetometer, optical flow, and stealthy GPS attacks with ramp (f(t)=f0+rt) and stair profiles. — [HTML](https://arxiv.org/html/2506.22423)
- Baselines: RARL, HRP (RL recovery plus PID fallback) and Baseline-RL. SA-PPO, PGD adversarial training and noise augmentation are not evaluated. — [HTML](https://arxiv.org/html/2506.22423)
- Multi-UAV is not evaluated. Detection is not quantitatively evaluated (attack-type classifier heads exist, but no accuracy is reported). — [HTML](https://arxiv.org/html/2506.22423)
- Results: ARMOR averages 88% success and 0 crashes under attacks, against 83% for RARL. Under stealthy attacks ARMOR scores 80.7%, RARL 63.2% and HRP 58.5%. Baseline-RL has 0% success under GPS and gyro attacks. Averaged over 5 seeds. — [HTML](https://arxiv.org/html/2506.22423)
- Overlap: A high (same simulator), B high (GPS drift and ramp), C low (RARL only, no l_inf baselines), D none (single UAV), E low.

**2. Robust MARL for Small UAS Separation Assurance under GPS Degradation and Spoofing** (Zongo, Fotiadis, Topcu, Wei; arXiv 2603.28900, Mar 2026, v3 Aug 2026) — [arXiv abs](https://arxiv.org/abs/2603.28900), [HTML](https://arxiv.org/html/2603.28900)
- Treats corrupted GPS broadcasts as a zero-sum game. The adversary corrupts the observation with per-step probability R. The closed-form perturbation is Xi = S - kappa * sign(grad V) (FGSM-like), and the paper adds a KL-regularisation bound on the safety gap. — [arXiv abs](https://arxiv.org/abs/2603.28900); [HTML](https://arxiv.org/html/2603.28900)
- Uses the BlueSky air-traffic simulator (en-route sUAS, not quadrotor dynamics). kappa_x = kappa_y = 60 m and kappa_v = 2 m/s. The whole state matrix is corrupted together, with no per-agent vs all-agent targeting setting. — [HTML](https://arxiv.org/html/2603.28900)
- Baseline: nominal policy only (R=0). No PGD, SA-PPO, iterative AT or noise augmentation. — [HTML](https://arxiv.org/html/2603.28900)
- Contamination is independent across time steps. The paper explicitly excludes correlated, slowly drifting "drag-off" attacks and expects the robust advantage to shrink under persistent attacks. No detectability and no 1-of-N analysis. — [HTML](https://arxiv.org/html/2603.28900)
- Results: near-zero NMACs up to R≈0.35. At R=0.95 the robust policy has about 5 NMACs per episode and the nominal policy about 18. — [HTML](https://arxiv.org/html/2603.28900)
- Overlap: A high (MARL), B medium (GPS framing, but i.i.d. bounded and not rate-limited), C low-medium (its defence is itself an l_inf/FGSM-style robust training, but it is not compared against realistic drift), D low, E none. Its explicit exclusion of drag-off attacks is a gap this study fills directly.

**3. Rigid-Covert GNSS Spoofing of UAV Swarms (RigidShift)** (Park, Yoo; arXiv 2608.06885, 7 Aug 2026) — [arXiv abs](https://arxiv.org/abs/2608.06885)
- Shows that a common translation ("RigidShift") preserves all pairwise distances and so defeats relative-only cross-check detectors. Derives a detection floor for an anchor-based residual detector and recovers non-anchored drones with Byzantine-robust alignment (median 0.39 m under about 10.1 m drift, 20 seeds). ArduPilot SITL and Gazebo, no RL. — [arXiv abs](https://arxiv.org/abs/2608.06885)
- Overlap: A none (classical control), B high (swarm-wide common shift), C none, D medium (swarm, anchor compromise), E high (detector floor). This is the source the study's "RigidShift-style" attack builds on. It is prior work on the attack, not on learned-policy robustness.

**4. Swarm Propagation Vulnerabilities / SwarmFuzz extensions** (Yao, Dash, Pattabiraman; arXiv 2606.00904, May 2026) — [arXiv abs](https://arxiv.org/abs/2606.00904)
- GPS spoofing of one "target drone" indirectly pushes neighbouring "victim drones" off course and can cause collisions. Fuzzers (SwarmFuzzGraph, SwarmFuzzBinary) search for these vulnerabilities in swarm control algorithms. The abstract does not say whether any controller is learned, and no detection is described. — [arXiv abs](https://arxiv.org/abs/2606.00904)
- Overlap: A low (classical swarm algorithms, as far as the abstract shows), B high, C none, D high (1-of-N propagation is the central idea), E none. This is strong prior evidence for H2 in classical swarms, so the study's H2 is novel only for learned parameter-shared policies.

**5. Curriculum-Guided Antifragile RL for UAV deconfliction under GNSS spoofing** (Panda, Perrusquia, Guo; arXiv 2506.21129, Jun 2025, v3 Oct 2026) — [arXiv abs](https://arxiv.org/abs/2506.21129)
- Trains with a curriculum of gradient-based observation perturbations and tests on fixed and dynamic GNSS spoofing, including "obstacle-luring" spoofing. Reports 99-100% success under fixed spoofing against 20-24% for the best robust baseline. No detector. Single agent as far as the abstract shows. — [arXiv abs](https://arxiv.org/abs/2506.21129)
- The paper lists multi-agent antifragile learning for UAV swarms under decentralised observation attacks as future work. — [arXiv PDF (search snippet)](https://www.arxiv.org/pdf/2506.21129)
- Overlap: A high, B medium-high, C medium (gradient l_p training evaluated on spoofing, but finding the opposite of a mismatch: transfer works), D none, E none. This is the most important counterpoint to H1. Its result (gradient-perturbation training transfers to GNSS spoofing) conflicts with the study's finding (small retention gains, missions not restored). The difference may come from the tasks (deconfliction vs hover), the attack form (fixed offset vs slow ramp) or the curriculum.
- A companion paper by Panda and Guo on policy switching for UAV deconfliction under adversarial attacks uses an ensemble of action-robust policies. — [arXiv 2506.21127](https://web3.arxiv.org/pdf/2506.21127)

**6. GPS Spoofing Attacks on AI-based Navigation Systems with Obstacle Avoidance in UAV** (Jung, Hong, Yoon; arXiv 2506.08445, Jun 2025) — [arXiv abs](https://arxiv.org/abs/2506.08445)
- Attacks a single DRL navigation UAV with GPS spoofing, modelled against PX4 EKF sensor fusion. The abstract mentions no robust training comparison and no swarm. Overlap: A high, B high, C none, D none, E low.

**7. Byzantine-resilient MARL formation control** (Ma et al., *Sensors* 26(14):4408, Jul 2026) — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13418820/), [DOI](https://doi.org/10.3390/s26144408)
- N=30 2-D mobile sensor agents (not drones). Six Byzantine message attacks, including stealthy subspace and collusive phantom-target attacks, with Byzantine ratios 0.05-0.33. Defences are MAPPO, Krum, CWMed, Safe-MAPPO and RS-MARL (trust plus CBF). No l_inf or PGD baselines. Detection is measured by precision, recall and F1 (F1 above 0.98 for collusive, random and stealthy attacks; ≤0.13 for adaptive and sign-flip; recall 0 for constant). None of the 360 contrasts survives Holm correction. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13418820/)
- Overlap: A medium (MARL, not drones), B medium (false position messages), C none, D high, E high. This is close to the study's Byzantine-neighbour arm, but in a different domain and without the l_inf comparison.

**8. Other related work**
- "Fully Byzantine-Resilient MARL" (arXiv 2609.25701): two-hop redundancy filtering of Byzantine edge messages, validated on multi-robot formation control. — [arXiv HTML](https://arxiv.org/html/2609.25701)
- Robust MARL for UAV systems countering Byzantine attacks (*Information* 2023): up to 60% better reward in cooperative navigation. — [DOI](https://doi.org/10.3390/info14110623)
- CAMA, collusive adversarial attacks in c-MARL (arXiv 2603.20390): notes that prior work mostly covers single-adversary, white-box observation or action perturbations, and names UAV swarms as an application. — [arXiv](https://arxiv.org/abs/2603.20390)
- Constrained black-box attacks on c-MARL (arXiv 2508.09275), observation-only adversaries across 22 environments. — [arXiv](https://arxiv.org/pdf/2508.09275)
- Survey of adversarial ML in MARL (ACM CSUR) catalogues RAD, ATLA and RORL observation defences. — [ACM](https://dl.acm.org/doi/10.1145/3708320)
- Hickling et al., CNN and LSTM detectors for adversarial attacks on a DRL UAV guidance system (arXiv 2206.02670): detection of l_p-style attacks for a single UAV. — [arXiv](https://arxiv.org/abs/2206.02670v1)
- ASGARD, an RL action-space guard for UAV resilience (arXiv 2609.20982). I saw only its references, not its abstract. — [arXiv](https://arxiv.org/pdf/2609.20982)
- Code: lpanjwani/marl-drones trains MAPPO and MADDPG drone groups on gym-pybullet-drones, with no adversarial component found. — [mirror](https://gh.r-mj.com/McFadden-S/MARSim) / search result [science.ecosyste.ms](https://science.ecosyste.ms/projects/27406)

### Inferences
- Overlap summary (A/B/C/D/E):
  - ARMOR: H/H/L/–/L
  - Zongo 2026: H/M/L-M/L/–
  - Park & Yoo RigidShift: –/H/–/M/H
  - Yao SwarmFuzz-SPV: L/H/–/H/–
  - Panda antifragile: H/M-H/M/–/–
  - Jung 2025: H/H/–/–/L
  - Ma Sensors 2026: M/M/–/H/H
- No found work reaches "high" on C. Nobody runs a head-to-head of PGD-AT, SA-PPO-style KL and noise augmentation against slow ramps, RigidShift and Byzantine attacks. The threat-model-mismatch framing (C crossed with B) and the damage-vs-detectability pairing for a learned swarm (E crossed with D crossed with A) look new.
- The novelty claim should be narrow. ARMOR already shows that a vanilla RL controller on gym-pybullet-drones fails under GPS drift and ramps. SwarmFuzz/SPV already shows that one spoofed drone propagates damage in classical swarms. RigidShift already exists as an attack with a detection-floor analysis. The study's new piece is quantifying whether standard l_inf certifications or defences transfer, doing so for a learned shared policy, and adding a detector so the paper can say the most damaging ramps are also the hardest to detect.
- Panda et al. report the opposite transfer result, which reviewers will raise. The write-up should discuss why gradient-perturbation training transferred to fixed GNSS spoofing there but not to rate-limited ramps here.
- Zongo et al. explicitly leave correlated drag-off attacks as future work. The study can cite this to motivate itself.
- The 2-drone scale and hover task are a weakness next to Ma et al. (N=30) and Zongo (high density), and should be presented as preliminary.

### Gaps
- I did not search Google Scholar, Semantic Scholar or IEEE Xplore directly. IEEE and ACM conference papers (for example CDC, ACC, DSN, RAID, USENIX Sec 2025-26) may be missing.
- I did not find full-text detail on Panda et al.'s baselines (whether they include SA-PPO or PGD-AT). This is needed to judge how directly it contradicts H1.
- I did not check MSc/PhD theses (ProQuest, university repositories), and found none.
- For ASGARD (2609.20982) and the infinity-measurement-error robust RL paper (arXiv 2502.16734), I saw titles and references only.

## Q2. Are there RL-based GPS-spoofing-resilient UAV navigation papers, and how do they differ?

### Takeaway
Yes. A small 2025-2026 cluster exists: ARMOR, Panda et al. (antifragile curriculum), Zongo et al. (MARL), and the DQN-based RLDM-UAV detection-and-mitigation work. They all propose a new defence and show that it beats baselines. None treats standard l_inf defences as the object of study, and none reports detectability alongside damage for a learned swarm.

### Cited Findings
- RLDM-UAV (IEEE): a deep Q-network detects spoofing and switches between GPS and vision navigation. Tested against random, replay and stealth attacks, reporting better detection accuracy than baselines. — [IEEE Xplore 11032088](https://ieeexplore.ieee.org/document/11032088/)
- In ARMOR, RL learns a spoof-robust latent state, and the paper argues adversarial training is costly and covers only attack types seen in training. — [arXiv 2506.22423](https://arxiv.org/abs/2506.22423)
- Panda et al. use curriculum gradient perturbations and evaluate on GNSS spoofing. — [arXiv 2506.21129](https://arxiv.org/abs/2506.21129)
- Zongo et al. use a closed-form adversary with KL regularisation in MARL. — [arXiv 2603.28900](https://arxiv.org/abs/2603.28900)
- Learning-based spoofing detectors (not controllers): QUADFormer, a transformer detector for quadrotors ([arXiv 2501.07597](https://arxiv.org/abs/2501.07597)); a 1D-CNN detector flight-tested on small UAVs ([PMC9739461](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9739461/)); adversarial-ML-hardened spoofing detection ([PMC11436244](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11436244/)); an RL GNSS-spoofing detector for ground vehicles ([arXiv 2108.08628](https://arxiv.org/pdf/2108.08628)).

### Inferences
- These papers differ from the study in purpose. They are method papers proposing a new defence. The study is a measurement and mismatch paper that asks whether the standard l_inf toolbox (PGD-AT, SA-PPO) carries over to spoofing. It is complementary, and could be extended by including ARMOR-style history encoders as a non-l_inf baseline.

### Gaps
- I could not confirm whether the RLDM-UAV paper uses multi-UAV settings. I saw only the abstract snippet.

## Q3. Do any 2025-2026 workshop papers, theses or benchmarks cover this?

### Takeaway
I found no benchmark for adversarial or spoofing robustness of UAV-swarm RL. I could not verify that names like "SafeDrones" or "RoboAttack" exist as such benchmarks. The search found no benchmark under those names covering this topic.

### Cited Findings
- A web search for observation-attack robustness in UAV-swarm MARL surfaced no standard benchmark. Panda et al. explicitly list swarm-level decentralised observation attacks as future work. — [arXiv 2506.21129](https://www.arxiv.org/pdf/2506.21129)
- RAVAGE, the attack-injection tool ARMOR uses, is the closest thing to reusable attack tooling on gym-pybullet-drones. — [ARMOR HTML](https://arxiv.org/html/2506.22423)
- A DRL robustness survey says sensor-level attacks (for example LiDAR spoofing) fall outside simple l_p models, and that adversarial training often fails under novel attacks. This supports the mismatch premise qualitatively, but the survey does not quantify it. — [ResearchGate survey](https://www.researchgate.net/publication/400104477_Towards_Robust_Agents_A_Survey_of_Adversarial_Attacks_and_Defenses_in_Deep_Reinforcement_Learning)
- In robotics, a quadrupedal-locomotion paper argues that attacks should be grounded in realistic deployment scenarios, since vanilla gradient attacks give impractical bang-bang perturbations. — [arXiv 2405.12424](https://arxiv.org/html/2405.12424v2)

### Inferences
- The study's attack suite (ramps, RigidShift, Byzantine) plus the calibrated chi-square detector could be released as a small benchmark. No equivalent was found.

### Gaps
- I did not search the proceedings of workshops (NeurIPS SafeGenAI/RL workshops, ICRA/IROS 2026 workshops, the ACM CCS AutoSec workshop) or thesis repositories.

## Q4. Is the research question still timely?

### Takeaway
Yes. GNSS jamming and spoofing remain a major, growing operational problem in European aviation in 2026. EASA revised its Safety Information Bulletin a fourth time in July 2026, and Baltic authorities report dozens of jamming sources. RL/MARL UAV controllers attacked through GPS are an active 2025-2026 arXiv topic, with at least six directly relevant preprints or papers found.

### Cited Findings
- EASA's SIB on GNSS outages and alterations was revised a fourth time in July 2026. It cites a notable rise in jamming and spoofing since February 2022 around the Mediterranean, Black Sea, Middle East, Baltic and Arctic. — [EASA, July 2026](https://www.easa.europa.eu/community/topics/gnss-jamming-and-spoofing-latest-july-2026)
- EASA and EUROCONTROL held a GNSS RFI workshop on 7-8 July 2026 in Brussels, referencing the OPSGROUP December 2024 report. — [EUROCONTROL slides](https://www.eurocontrol.int/system/files/2026-07/gnss-rfi-workshop_slides_final.pdf)
- A European Aviation Action Plan for GNSS Interference (EASA and EUROCONTROL) was reported in March 2026. — [RNT Foundation](https://rntfnd.org/2026/03/28/european-aviation-action-plan-for-gnss-interference-easa-eurocontrol/)
- Lithuanian authorities estimate more than 30 GNSS jamming sources operated in Kaliningrad and the Baltic Sea during 2025, and pilot reports continued into March 2026. — [LRT, 9 Mar 2026](https://www.lrt.lt/en/news-in-english/19/2862230/gps-jamming-incidents-reported-by-pilots-continue-in-lithuania-regulator-says)
- ICAO SAM regional briefing on GNSS vulnerabilities and threats, September 2026. — [ICAO PDF](https://www.icao.int/sites/default/files/SAM/MeetingDocs/2026/0902-Taller-Radionavegacion-NAMCARSAM/2.%20Presentaciones%20-%20Presentations/ICAO-SAM-GNSS-Vulnerabilities-Threats-SEP2026.pdf)
- The density of 2025-2026 research is itself evidence of timeliness: ARMOR at ICRA 2026, Zongo et al. (Mar-Aug 2026), RigidShift (Aug 2026), SPV fuzzing (May 2026), Panda et al. v3 (Oct 2026). — URLs above.

### Inferences
- Timeliness is strong, but the field is getting crowded quickly. RigidShift appeared in Aug 2026 and Zongo v3 in Aug 2026, so the study should be posted soon and should cite all of the above.

### Gaps
- I did not verify OPSGROUP's own 2025-2026 statistics or EASA occurrence counts. Aggregated figures such as "tens of thousands of flights" come from low-reliability secondary sites, so I left them out.
- I found no sourced figures on the growth of learned (RL) swarm controllers in deployed or military drones, for example in Ukraine. This needs a separate search.
