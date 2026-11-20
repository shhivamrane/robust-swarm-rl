# Citation verification: drone-swarm GPS-spoofing / robust-RL references (checked 2026-11-19)

Method: bibliographic metadata pulled from the arXiv API (export.arxiv.org) and the Crossref API. Full PDFs of the six key arXiv papers (2506.21129v3, 2506.22423v2, 2603.28900v3, 2608.06885v1, 2606.00904v1, 2409.11405v1), SA-PPO (2003.08938v7) and Kerns et al. 2014 (author preprint) were downloaded and searched for the exact facts. Quotes below come from that text. Legend: VERIFIED = matches the claim as given; CORRECTED = exists but the flagged detail is wrong; NOT VERIFIED = could not be confirmed from a primary source.

## 1. CurAd: arXiv 2506.21129 (Panda, Perrusquia, Guo)

### Takeaway
CORRECTED. The title has no "CurAd" in it. It is a single-agent UAV (one ownship among dynamic 3-D obstacles), DDPG-based, preprint only. The 99-100% vs 20-24% headline is verified, but the 20-24% belongs to the *best robust baseline*, and vanilla DDPG did better than that. The test-time "fixed" spoof is a constant bias (offset), not a ramp. The separate "dynamic" attack is rate- and acceleration-bounded.

### Cited Findings
- Full citation: Deepak Kumar Panda, Adolfo Perrusquía, Weisi Guo, "Curriculum-Adapted Robust Reinforcement Learning for UAV Deconfliction in Adversarial Environments," arXiv:2506.21129 (v1 26 Jun 2025; v3 10 Oct 2026), cs.LG. No journal_ref or DOI. The PDF uses the IEEE "Journal of LaTeX Class Files" template, so no venue is confirmed — [arXiv](https://arxiv.org/abs/2506.21129)
- Abstract (quote): "Under fixed spoofing conditions, the curriculum-adapted (CurAd) policy maintained approximately 99-100% mission success across the evaluated aerial-traffic densities, compared with approximately 20-24% success rates obtained from the best-performing robust baseline, while non-robust vanilla baseline achieved higher but considerably lower than CurAd success rates. Under dynamic obstacle-luring spoofing attacks, it achieved the highest episodic rewards while reducing the median mission-completion steps by up to approximately 22% relative to the best performing robust-RL baseline." — [arXiv PDF](https://arxiv.org/pdf/2506.21129)
- Named baselines: Vanilla DDPG, Action-Robust DDPG (PR-MDP and NR-MDP), Adversarial Meta, and SA-MDP/AutoLiRPA (ε = 4.0, 40 training episodes). Quote: "adversarial Meta, NR-MDP, and AutoLiRPA exhibited almost complete mission failure, while DDPG and PR-MDP achieved only limited success. It is also noteworthy that vanilla DDPG outperforms several robust baselines under fixed spoofing." Mission horizon is 500 steps — [arXiv PDF](https://arxiv.org/pdf/2506.21129)
- Setting: a single UAV doing point-to-point navigation "while deconflicting against 3D obstacle trajectories" (attractive/repulsive flow field). It is not multi-agent — [arXiv PDF](https://arxiv.org/pdf/2506.21129)
- Fixed attack form (quote): "a persistent position bias produced by a fixed pseudorange offset at the receiver (constant code-phase bias) rather than continuously accelerating drift." The ablation evaluates under "a constant spoofing bias of 0.05 units and eight dynamic obstacles across 100 testing episodes" — [arXiv PDF](https://arxiv.org/pdf/2506.21129)
- Dynamic "obstacle-luring" attack parameters (quote): "position bias p of 8m, velocity bias v of 2m/s, bounded bias rate of rmax = 1.2, delayed bias acceleration amax = 0.85 while considering low-amplitude receiver noise σrec = 0.05" (units for rmax/amax not given in the extracted text) — [arXiv PDF](https://arxiv.org/pdf/2506.21129)
- Curriculum schedule: PGD adversarial observations with 10 steps, "curriculum increment of (Δε = 0.25)", run up to ε = 5.0. Checkpoints at ε = 3.0, 4.0 and 5.0 were examined, and "the ε = 4.0 checkpoint was retained as the deployment policy." An ablation with Δε = 1.0 and 2.0 gave worse results. The starting ε is not stated numerically in the extracted text — [arXiv PDF](https://arxiv.org/pdf/2506.21129)

### Inferences
- "Fixed offset" is the right description. Do not call CurAd's main test a ramp. Only the dynamic attack is rate-limited.
- The "0.05 units" bias is probably in normalised observation units, but the paper does not say.

### Gaps
- Initial ε and the physical metre magnitude of the main fixed-spoof test were not found in the text-extracted PDF (Greek symbols were lost in extraction). NOT VERIFIED.

## 2. ARMOR: arXiv 2506.22423 (Dash, Chan, Lawrence, Pattabiraman)

### Takeaway
VERIFIED with one correction: the GPS drift range is **1-20 m**, not mm. Venue is ICRA 2026 per the arXiv comment. The simulator is gym-pybullet-drones. It is a single quadcopter.

### Cited Findings
- Full citation: Pritam Dash, Ethan Chan, Nathan P. Lawrence, Karthik Pattabiraman, "ARMOR: Robust Reinforcement Learning-based Control for UAVs under Physical Attacks," arXiv:2506.22423 (v1 27 Jun 2025, v2 2 Aug 2026). arXiv comment: "Published at ICRA'2026" (no DOI found) — [arXiv](https://arxiv.org/abs/2506.22423)
- Table II: GPS bias type "drift", bias range "1-20 m", attack duration "up to 60s". Other sensors: gyro 1-90 deg oscillatory, accel 0.5-1 m/s², magnetometer 10-90 deg random, optical flow 0.1-0.5 m/s — [arXiv PDF](https://arxiv.org/pdf/2506.22423)
- Simulator: "The UAV dynamics are simulated using gym-pybullet [30], an OpenAI Gym-compatible environment built on the PyBullet physics engine" — [arXiv PDF](https://arxiv.org/pdf/2506.22423)
- Stealthy attacks: "(1) ramp profiles, where the injected bias grows continuously at a fixed rate (f(t) = f0 + rt), and (2) stair profiles, where the bias increases in discrete increments at fixed intervals (f(tk) = f(tk-1) + δ). The ramp rates and bias increments chosen all fall within the bounds of Table II." No specific r or δ values are given. Table IV (stealthy): success HRP 58.5%, RARL 63.2%, ARMOR 80.7%. Crash 22.0 / 18.4 / 0%. State drift 9.1±1.5 / 7.4±1.2 / 3.2±0.9 m — [arXiv PDF](https://arxiv.org/pdf/2506.22423)
- Baseline-RL claim (quote): "The baseline-RL completely fails under this attack, with a 0% mission success rate and a 100% crash rate. The trajectory deviation is severe (> 0.9m)". Table III GPS row: HRP 40% success / 50% crash, RARL 82% / 0, ARMOR 87% / 0 — [arXiv PDF](https://arxiv.org/pdf/2506.22423)

### Gaps
- Whether v1 said "mm" was not checked. v2 says m. No IEEE Xplore DOI found for the ICRA 2026 version.

## 3. Zongo, Fotiadis, Topcu, Wei: arXiv 2603.28900

### Takeaway
VERIFIED. This is MARL (sUAS separation assurance) in the BlueSky simulator, under review (no venue). It explicitly excludes correlated drag-off attacks. The threat box is 60 m position / 2 m/s velocity (plus a heading term).

### Cited Findings
- Full citation: Alex Zongo, Filippos Fotiadis, Ufuk Topcu, Peng Wei, "Robust Multi-Agent Reinforcement Learning for Small UAS Separation Assurance under GPS Degradation and Spoofing," arXiv:2603.28900 (v1 30 Mar 2026, v3 29 Aug 2026), cs.RO. Comment: "This work has been submitted to the IEEE for possible publication" — [arXiv](https://arxiv.org/abs/2603.28900)
- Exclusion quote: "First, contamination is independent across time steps, whereas operational GNSS attacks are typically correlated. In a drag-off attack, the spoofer matches the authentic signal, captures the receiver's tracking loops, and then walks the reported position away from truth slowly enough that the implied motion remains physically plausible [6], [23]. The resulting deviation is smooth and self-consistent rather than independently resampled. An adversary that commits to a direction over many steps is not covered by Definition 1, and we expect the improvement over the nominal policy reported in Fig. 3 to diminish as the attack becomes more persistent." ([23] = Psiaki & Humphreys 2016) — [arXiv PDF](https://arxiv.org/pdf/2603.28900)
- Threat box: "The corruption bound is chosen from reported urban GNSS error magnitudes (e.g., εx = εy = 60m, εv = 2m/s, εψ = 5)". The adversary perturbs with probability R. The paper reports "near-zero collision rates under corruption levels up to 35%" over 100 episodes — [arXiv PDF](https://arxiv.org/pdf/2603.28900)
- Simulator: "designed within the BlueSky air traffic simulator [22]". Vehicles are modelled on the Amazon MK30, cruise 20 m/s, speed range [7.5, 36] m/s — [arXiv PDF](https://arxiv.org/pdf/2603.28900)

### Gaps
- Units of εψ (degrees, presumably) were lost in extraction.

## 4. RigidShift: arXiv 2608.06885 (Park & Yoo)

### Takeaway
VERIFIED, with nuance. The 20/20 detection is by an *offline per-drone EKF raw-innovation monitor* (non-geometric), on Tier-2 ArduPilot SITL at 2/5/10/20 cm/s. Its threshold is set at a 5% false-alarm quantile, and the held-out false alarm was 1/10 (10%). The relative-geometry detectors are the ones that are blind. 5.7x = 5.9 s to 33.4 s. Preprint only.

### Cited Findings
- Full citation: Minseok Park, Joon Soo Yoo (Jeonbuk National University), "Rigid-Covert GNSS Spoofing of UAV Swarms: A Structural Blind Spot, Its Detection Limit, and Absolute-Anchor Defenses," arXiv:2608.06885v1 (7 Aug 2026), cs.CR. Comment: "15 pages, 15 figures, Simulation-based study". No venue or DOI — [arXiv](https://arxiv.org/abs/2608.06885)
- Detection quote: the monitor uses the "peak of the smoothed absolute innovation; the threshold is calibrated at the 5% false-alarm quantile of the no-attack runs. On the Tier-2 ArduPilot SITL harvest it detects the common-mode covert ramp on 20/20 attack runs at every tested rate (2, 5, 10, 20 cm/s; Clopper–Pearson 95% CI [0.84, 1.0]). The corresponding held-out (leave-one-out) false alarm was 1/10 no-attack runs (10%, roughly double the 5% target)". A finer sweep down to 0.25 cm/s shows the monitor "near its floor" — [arXiv PDF](https://arxiv.org/pdf/2608.06885)
- Relative-only blindness: their reproduction of a semidefinite-feasibility detector "flags a common-mode ramp at only 1.7%--below its 5% false-alarm floor" — [arXiv PDF](https://arxiv.org/pdf/2608.06885)
- Back-loaded: "a back-loaded polynomial delays time-to-detect 5.7×". Table 8: "Back-loaded ramp time-to-detect 5.9 → 33.4 s (5.7×)" (exp. e32). This is detection by their anchor detector. The minimax bootstrap "cuts undetected drift from 4.80 to 0.36 m" — [arXiv PDF](https://arxiv.org/pdf/2608.06885)

### Inferences
- If you cite "20/20", also give the 10% held-out false-alarm rate and say it is a bare alarm without position recovery. The authors stress this.

## 5. SwarmFuzz (DSN 2023) vs 2026 extension (arXiv 2606.00904)

### Takeaway
48.8% is the DSN 2023 SwarmFuzz result, repeated in the 2026 extension as "SwarmFuzzGraph". 60.2% and 86.5% are new in the 2026 extension. They are SwarmFuzzBinary's average success rates on the two swarm control algorithms (A1 = Vicsek at 60.2%, A2 = Olfati-Saber at 86.5%).

### Cited Findings
- DSN: Yingao Elaine Yao, Pritam Dash, Karthik Pattabiraman, "SwarmFuzz: Discovering GPS Spoofing Attacks in Drone Swarms," 2023 53rd Annual IEEE/IFIP DSN, pp. 366-375, DOI 10.1109/DSN58367.2023.00043 — [Crossref/DOI](https://doi.org/10.1109/DSN58367.2023.00043). Abstract reports "an average success rate of 48.8%", with 10x higher success and 3x lower runtime than random fuzzing (via search summary of the author PDF; my direct PDF download returned HTML) — [author PDF](https://elaineyao.github.io/assets/pdf/DSN23_SwarmFuzz.pdf)
- Extension: Yingao Elaine Yao, Pritam Dash, Karthik Pattabiraman, "Framework for Discovering GPS Spoofing Attacks in Drone Swarms," arXiv:2606.00904v1 (30 May 2026). No venue — [arXiv](https://arxiv.org/abs/2606.00904)
- Quote: "SwarmFuzzGraph can achieve an average success rate of 48.8% in finding SPVs across swarm configurations, while SwarmFuzzBinary can achieve an average success rate of 60.2% and 86.5% in each swarm control algorithm". Also: "SwarmFuzzBinary also has a higher success rate in finding SPVs in A2 (Avg. 86.5%) than in A1 (Avg. 60.2%)". SwarmFuzzGraph "did not find any SPVs in the Olfati-Saber algorithm". "We originally described SwarmFuzzGraph in the conference version of this paper [62]." Simulator is SwarmLab — [arXiv PDF](https://arxiv.org/pdf/2606.00904)

### Inferences
- A1 = Vicsek and A2 = Olfati-Saber follows from the order "Vicsek [59] and Olfati-Saber [42]" and from SwarmFuzzGraph failing on A2. The A1/A2 labels were not seen defined verbatim in the extract.

## 6. Chen, Dong, Duan, ICC 2025

### Takeaway
VERIFIED as existing: "GPS Swarm Spoofing: Theoretical Analysis and Practical Solutions," ICC 2025. The specific "N ≤ 9 receivers" claim is NOT VERIFIED (full text not read).

### Cited Findings
- Wenxin Chen, Yingfei Dong, Zhenhai Duan, "GPS Swarm Spoofing: Theoretical Analysis and Practical Solutions," ICC 2025 - IEEE International Conference on Communications, pp. 3345-3350, DOI 10.1109/ICC52391.2025.11161002 — [Crossref/DOI](https://doi.org/10.1109/ICC52391.2025.11161002)
- Precursor: same authors, "Impacts of a Single GPS Spoofer on Multiple Receivers: Formal Analysis and Experimental Evaluation," IEEE CCNC 2024, pp. 127-134, DOI 10.1109/CCNC51664.2024.10454872. It analyses a single spoofer making receivers at different locations see the same position — [Crossref/DOI](https://doi.org/10.1109/CCNC51664.2024.10454872); [NSF PAR](https://par.nsf.gov/servlets/purl/10564946)

### Gaps
- The "N ≤ 9 receivers" bound was not checked against either paper's text.

## 7. Classic spoofing references

### Takeaway
All exist. One correction: Jansen et al. ACSAC 2016 is titled "Multi-receiver GPS Spoofing Detection: Error Models and Realization". It is not a crowd-sourcing paper; the crowd-sourced one is Crowd-GPS-Sec at IEEE S&P 2018. Kerns et al. state no explicit "drag-off rate in m/s" in the passages I extracted. The velocity-related numbers are given below.

### Cited Findings
- Humphreys, Ledvina, Psiaki, O'Hanlon, Kintner, "Assessing the Spoofing Threat: Development of a Portable GPS Civilian Spoofer," Proc. ION GNSS 2008, Savannah GA, pp. 2314-2325 (pages from secondary reference list) — [author preprint](https://rnl.ae.utexas.edu/images/stories/files/papers/ion2008r01_for_distributionW.pdf)
- Tippenhauer, Pöpper, Rasmussen, Čapkun, "On the requirements for successful GPS spoofing attacks," ACM CCS 2011, pp. 75-86, DOI 10.1145/2046707.2046719 — [DOI](https://doi.org/10.1145/2046707.2046719)
- Psiaki & Humphreys, "GNSS Spoofing and Detection," Proceedings of the IEEE 104(6):1258-1270, June 2016, DOI 10.1109/JPROC.2016.2526658 — [DOI](https://doi.org/10.1109/JPROC.2016.2526658)
- Noh, Kwon, Son, Shin, Kim, Choi, Kim, "Tractor Beam: Safe-hijacking of Consumer Drones with Adaptive GPS Spoofing," ACM TOPS 22(2):1-26, 2019, DOI 10.1145/3309735 (subtitle from memory; Crossref returns the title as "Tractor Beam") — [DOI](https://doi.org/10.1145/3309735)
- Kerns, Shepard, Bhatti, Humphreys, "Unmanned Aircraft Capture and Control Via GPS Spoofing," J. Field Robotics 31(4):617-636, 2014, DOI 10.1002/rob.21513 — [DBLP](https://dblp.org/rec/journals/jfr/KernsSBH14)
  - From the full text: "target velocity estimates are required to be accurate to about 2 m/s for covert tracking loop capture". Live PLL-capture tests used velocity offsets of 1, 2, 3, 5 m/s (Doppler 5.3-26.3 Hz). GPS SPS precision is "better than 3 m in position and 10 cm/s in velocity". Field-test drag rates in m/s were not found — [author preprint](https://rnl.ae.utexas.edu/images/stories/files/papers/unmannedCapture.pdf)
- Jansen, Tippenhauer, Pöpper, "Multi-receiver GPS Spoofing Detection: Error Models and Realization," ACSAC 2016, DOI 10.1145/2991079.2991092 — [CPS-VO](https://archive.cps-vo.org/node/35536); [ACSAC program](https://acsac.org/2016/program-files/s62.html)
- (If crowd-sourced detection is what you meant:) Jansen, Schäfer, Moser, Lenders, Pöpper, Schmitt, "Crowd-GPS-Sec: Leveraging Crowdsourcing to Detect and Localize GPS Spoofing Attacks," IEEE S&P 2018, pp. 1018-1031, DOI 10.1109/SP.2018.00012 — [DOI](https://doi.org/10.1109/SP.2018.00012)

### Gaps
- Kerns: an explicit field-test drag-off rate is NOT VERIFIED. Don't attribute a m/s drag rate to Kerns without checking the field-test section by hand.

## 8. arXiv IDs (all VERIFIED via arXiv API)

### Takeaway
All 15 IDs resolve to the expected papers. Venues below come from arXiv comment fields where present.

### Cited Findings (source for all: [arXiv API](https://export.arxiv.org/api/query?id_list=2106.05087,2210.05927,2008.01976,2106.09292,1702.02284,1905.10615,2003.03722,2307.16212,2206.10158,2108.03803,2003.08938,2101.08452,2307.12062,2310.10810,2212.02705))
- 2106.05087 PA-AD: Sun, Zheng, Liang, Huang, "Who Is the Strongest Enemy? Towards Optimal and Efficient Evasion Attacks in Deep RL," ICLR 2022.
- 2210.05927 WocaR-RL: Liang, Sun, Zheng, Huang, "Efficient Adversarial Training without Attacking: Worst-Case-Aware Robust Reinforcement Learning," NeurIPS 2022.
- 2008.01976 RADIAL: Oikarinen, Zhang, Megretski, Daniel, Weng, "Robust Deep Reinforcement Learning through Adversarial Loss" (no venue in arXiv comment; NeurIPS 2021 is from memory, NOT VERIFIED).
- 2106.09292 CROP: Wu, Li, Huang, Vorobeychik, Zhao, Li, "CROP: Certifying Robust Policies for Reinforcement Learning through Functional Smoothing," ICLR 2022.
- 1702.02284: Huang, Papernot, Goodfellow, Duan, Abbeel, "Adversarial Attacks on Neural Network Policies" (no venue in arXiv; ICLR 2017 workshop is NOT VERIFIED).
- 1905.10615: Gleave, Dennis, Wild, Kant, Levine, Russell, "Adversarial Policies: Attacking Deep Reinforcement Learning," ICLR 2020.
- 2003.03722: Lin, Dzeparoska, Zhang, Leon-Garcia, Papernot, "On the Robustness of Cooperative Multi-Agent Reinforcement Learning" (venue not in arXiv; NOT VERIFIED).
- 2307.16212: He, Han, Su, Han, Zou, Miao, "Robust Multi-Agent Reinforcement Learning with State Uncertainty," TMLR (06/2023).
- 2206.10158: Sun, Zheng, Hassanzadeh, Liang, Feizi, Ganesh, Huang, "Certifiably Robust Policy Learning against Adversarial Communication in Multi-agent Systems" (venue NOT VERIFIED).
- 2108.03803: Xue, Qiu, An, Rabinovich, Obraztsova, Yeo, "Mis-spoke or mis-lead: Achieving Robustness in Multi-Agent Communicative Reinforcement Learning," AAMAS 2022.
- 2003.08938 SA-PPO / SA-MDP: Zhang, Chen, Xiao, Li, Liu, Boning, Hsieh, "Robust Deep Reinforcement Learning against Adversarial Perturbations on State Observations," NeurIPS 33 (2020):21024-21037.
- 2101.08452 ATLA: Zhang, Chen, Boning, Hsieh, "Robust Reinforcement Learning on State Observations with Learned Optimal Adversary," ICLR 2021.
- 2307.12062 GRAD: Liang, Sun, Zheng, Liu, Eysenbach, Sandholm, Huang, McAleer, "Game-Theoretic Robust Reinforcement Learning Handles Temporally-Coupled Perturbations," ICLR 2024.
- 2310.10810 ERNIE: Bukharin, Li, Yu, Zhang, Chen, Zuo, Zhang, Zhang, Zhao, "Robust Multi-Agent Reinforcement Learning via Adversarial Regularization: Theoretical Foundation and Stable Algorithms" (no venue in arXiv; NeurIPS 2023 NOT VERIFIED).
- 2212.02705: Han, Su, He, Han, Yang, Zou, Miao, "What is the Solution for State-Adversarial Multi-Agent Reinforcement Learning?," TMLR.

## 9. Core claims

### Takeaway
All verified. Gilmer et al. is an arXiv preprint (1807.06732). SA-PPO does claim clean performance similar to PPO on Walker2d/Hopper and *better* on Humanoid. The Mo & Sinopoli 2010 FDI paper is a CPS Week workshop paper.

### Cited Findings
- Gilmer, Adams, Goodfellow, Andersen, Dahl, "Motivating the Rules of the Game for Adversarial Example Research," arXiv:1807.06732 (2018), no venue listed — [arXiv](https://arxiv.org/abs/1807.06732)
- Tramèr & Boneh, "Adversarial Training and Robustness for Multiple Perturbations," NeurIPS 2019, arXiv:1904.13000 — [arXiv](https://arxiv.org/abs/1904.13000)
- Laidlaw, Singla, Feizi, "Perceptual Adversarial Robustness: Defense Against Unseen Threat Models," ICLR 2021, arXiv:2006.12655 — [arXiv](https://arxiv.org/abs/2006.12655)
- Mo & Sinopoli, "False data injection attacks in control systems," First Workshop on Secure Control Systems (SCS), CPS Week 2010 (Kalman filter + LQG setting) — [author page](https://yilinmo.github.io/papers/scs2010.html); [PDF](https://ptolemy.berkeley.edu/projects/truststc/conferences/10/CPSWeek/papers/scs1_paper_7.pdf)
- Mo & Sinopoli, "Secure control against replay attacks," 47th Allerton Conference 2009, pp. 911-918, DOI 10.1109/ALLERTON.2009.5394956 — [DOI](https://doi.org/10.1109/ALLERTON.2009.5394956)
- Related: Mo, Garone, Casavola, Sinopoli, "False data injection attacks against state estimation in wireless sensor networks," IEEE CDC 2010, pp. 5967-5972, DOI 10.1109/CDC.2010.5718158 — [DOI](https://doi.org/10.1109/CDC.2010.5718158)
- SA-PPO quote: "SA-PPO achieves natural performance (without attacks) similar to that of vanilla PPO in Walker2d and Hopper, and significantly improves the reward in Humanoid environment" — [arXiv PDF](https://arxiv.org/pdf/2003.08938v7)

### Gaps
- The SA-PPO claim covers Walker2d, Hopper and Humanoid only. "Little or no clean loss on MuJoCo" should be worded to match. Other environments (e.g. HalfCheetah, Ant) were not checked.

## 10. Khazraei et al.

### Takeaway
VERIFIED. The CDC 2024 paper uses a linear-in-time GPS bias a_k = −C·t_k with C = 0.05, which is 5 cm/s if t is in seconds (the paper doesn't write the unit). This produced a 10 m endpoint deviation while χ² and CUSUM detectors (p_FA = 0.001) stayed at chance. TAC 2024 is "Attacks on Perception-Based Control Systems: Modeling and Fundamental Limits."

### Cited Findings
- Amir Khazraei, Haocheng Meng, Miroslav Pajic, "Black-box Stealthy GPS Attacks on Unmanned Aerial Vehicles," 2024 IEEE 63rd CDC, pp. 2857-2862, DOI 10.1109/CDC56724.2024.10885819; arXiv:2409.11405 — [DOI](https://doi.org/10.1109/CDC56724.2024.10885819); [arXiv](https://arxiv.org/abs/2409.11405)
- Attack: "ak = −C tk ... where tk+1 = (k+1)Td ... the constants cx, cy and cz in the vector C ∈ R3 are chosen by the attacker". "Using the attacks from (19) with C = 0.05 ... The attack causes the drone to deviate by 10m from its intended endpoint". χ² and CUSUM ADs use "false alarm threshold of pFA = 0.001". "The average true detection rate closely matches the average false detection rate for both ADs" over 5000 experiments. MATLAB quadcopter model, square waypoint mission of 100 m sides — [arXiv PDF](https://arxiv.org/pdf/2409.11405)
- Khazraei, Pfister, Pajic, "Attacks on Perception-Based Control Systems: Modeling and Fundamental Limits," IEEE TAC 69(11):7726-7741, 2024, DOI 10.1109/TAC.2024.3401022; arXiv:2206.07150 — [Duke Scholars](https://scholars.duke.edu/publication/1632543); [arXiv](https://arxiv.org/abs/2206.07150)

### Gaps
- "5 cm/s" depends on reading C in m/s. The paper gives C = 0.05 without units, and whether C is applied per axis or as a vector norm was not checked in the extract.
