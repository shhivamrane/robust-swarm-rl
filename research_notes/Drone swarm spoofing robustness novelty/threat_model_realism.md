# Threat-model realism: critiques of l_p threat models, temporally structured / physical attacks on learned controllers, robustness trade-offs, and the CPS stealth-vs-damage view

Notes compiled 2026-11-18. The source budget was limited to about 15 tool calls. Items marked **[not fetched this session]** are well-known papers whose URL and core claim come from prior knowledge, not from a page read here. Verify them before quoting exact numbers.

## General critiques of l_p threat models and robustness transfer across threat models

### Takeaway
There is a mature, citable line of work arguing that l_p balls are a convenient proxy rather than a realistic threat model, and that robustness in one perturbation family does not transfer to others. Gilmer 2018, Kang/Kaufmann ImageNet-UA, Tramer & Boneh 2019, Laidlaw 2021 and Apruzzese 2023 together give strong support for a "threat-model mismatch" framing. All of this work is in vision or security ML, not control, which leaves room for the project's contribution.

### Cited Findings
- **Apruzzese, Anderson, Dambra, Freeman, Pierazzi, Roundy (2023), "Real Attackers Don't Compute Gradients": Bridging the Gap Between Adversarial ML Research and Practice.** IEEE SaTML 2023, pp. 339-364, DOI 10.1109/SaTML54575.2023.00031.
  - Position paper: real-world evidence suggests actual attackers use simple tactics to subvert ML systems, so practitioners have not prioritised adversarial-ML defences.
  - Presents three industry case studies and calls for "precise and cost-driven threat modeling".
  - [arXiv 2212.14315](https://arxiv.org/abs/2212.14315v1); [researchr record](https://researchr.org/publication/ApruzzeseADFPR23)
- **Kang, Sun, Hendrycks, Brown, Steinhardt (2019; later versions led by Kaufmann et al.), Testing Robustness Against Unforeseen Adversaries.** arXiv 1908.08016.
  - Introduces ImageNet-UA, a suite of non-l_p attacks: 4 in v1 and 18 in v4, so the count differs across versions.
  - Finds that "prevailing L_inf robustness assessments give a narrow account of model robustness".
  - Standard robustness techniques are beaten by alternative training strategies on unforeseen attacks.
  - Motivation: adversaries "adapt and evolve their attacks".
  - [arXiv 1908.08016](https://arxiv.org/abs/1908.08016v4)
- **Gilmer, Adams, Goodfellow, Andersen, Dahl (2018), Motivating the Rules of the Game for Adversarial Example Research.** arXiv 1807.06732.
  - Argues that the small-l_p "indistinguishable perturbation" game is rarely the realistic security threat.
  - Says real threat models should be stated in terms of attacker goals and capabilities in the application. **[not fetched this session]**
  - [arXiv 1807.06732](https://arxiv.org/abs/1807.06732)
- **Tramer & Boneh (2019), Adversarial Training and Robustness for Multiple Perturbations.** NeurIPS 2019.
  - Shows that adversarial training against one l_p family (e.g. l_inf) gives poor robustness to others (l_1, l_2, spatial).
  - Shows that robustness trade-offs exist between perturbation types. **[not fetched this session]**
  - [arXiv 1904.13000](https://arxiv.org/abs/1904.13000)
- **Laidlaw, Singla, Feizi (2021), Perceptual Adversarial Robustness: Defense Against Unseen Threat Models.** ICLR 2021.
  - Proposes the LPIPS-bounded "perceptual" threat model.
  - Shows that l_p-trained models fail on unseen threat models, and that perceptual adversarial training generalises better. **[not fetched this session]**
  - [arXiv 2006.12655](https://arxiv.org/abs/2006.12655)
- **Uesato et al. (2018)** was characterised in a search snippet as arguing that the l_p model is "merely a convenient local approximation". It was also described as using a physically realistic threat model that disallows direct observation modification. That snippet was not traced to its source page, so attribute it with care. [search result pointing to arXiv 1905.10615 context](https://arxiv.org/pdf/1905.10615)

### Inferences
- Tramer & Boneh's "robustness to one perturbation set does not transfer" is the closest general-ML analogue of the project's hypothesis H1. The project's twist is that the mismatched threat is temporally structured and physically parameterised (m, m/s), not another per-sample norm.
- Apruzzese et al. support choosing simple, physically motivated GPS attacks (step, ramp) over gradient attacks as the "realistic" ones. Real GPS spoofers do not have white-box gradient access to the policy.

### Gaps
- The exact quotes and figures from Gilmer 2018, Tramer & Boneh 2019 and Laidlaw 2021 were not re-read this session.
- No multi-norm or unforeseen-attack benchmark for continuous control or RL was found in this session.

## RL-specific critiques and physically plausible or temporally coupled attacks

### Takeaway
Robust-RL work has started to question the i.i.d. per-step l_p state-perturbation model:
- Liang et al. (ICLR 2024) on temporally coupled perturbations.
- Korkmaz (AAAI 2023) on adversarially trained policies being less robust to "natural" sensitive directions.
- A 2025 paper on environmental-state perturbations.
- A 2026 paper on likelihood-constrained adversarial observations.

On drones specifically, 2025-2026 preprints study GPS spoofing against DRL navigation (Jung et al. 2025) and robust MARL under GPS spoofing (Zongo et al. 2026). The latter uses a KL-regularised SA-style defence but, from its abstract, does not test transfer from l_inf. This is the most important near-neighbour for novelty.

### Cited Findings
- **Liang, Sun, Zheng, Liu, Eysenbach, Sandholm, Huang, McAleer, Game-Theoretic Robust RL Handles Temporally-Coupled Perturbations (GRAD).** ICLR 2024; earlier version at an ICML 2023 workshop. [arXiv 2307.12062](https://arxiv.org/abs/2307.12062); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/c8b2f897e45770595656a79a9ad91e89-Abstract-Conference.html)
  - **Claim:** prior robust RL assumes perturbations are independent across time, while real uncertainty is temporally coupled. [arXiv 2307.12062](https://arxiv.org/abs/2307.12062)
  - **Definition:** a standard per-step bound ‖s_t − s̃_t‖ ≤ ε, plus a coupling bound ‖(s_t − s̃_t) − (s_{t+1} − s̃_{t+1})‖ ≤ ε̄, with ε̄ = ε/5 (or ε/10 in smaller environments). [arXiv html v3](https://arxiv.org/html/2307.12062v3)
    - This is structurally a rate limit on the perturbation, which makes it the closest RL formalism to a GPS ramp.
    - It still lives in normalised l_p space, not in physical units.
  - **Evidence:** under short-term memorised temporally coupled attacks, average reward was:

    | Environment | PA-ATLA-PPO | WocaR-PPO | GRAD |
    |---|---|---|---|
    | Humanoid | 1573 ± 232 | 2017 ± 213 | 2736 ± 269 |
    | Hopper | 2334 | 2256 | 2869 |

    Source: [arXiv html v3](https://arxiv.org/html/2307.12062v3)
  - The text claims GRAD averages 45% higher than the strongest baseline under temporally coupled state attacks. [arXiv html v3](https://arxiv.org/html/2307.12062v3)
  - The paper says defending against "unrealistic, non-coupled perturbations may result in an overly conservative policy". It also says existing methods "become too conservative and can fail to perform a good defense under the temporally-coupled attacks". [arXiv html v3](https://arxiv.org/html/2307.12062v3)
  - Caveat: the paper's coupled attacker is *weaker* per step (it is a subset of the ε-ball). Its point is that defending against the full ε-ball is over-conservative, not that the coupled attack is stronger. This differs from the project's GPS ramp, whose cumulative offset (10-60 m) far exceeds any l_inf ε used in training.
- **Korkmaz (2023), Adversarial Robust Deep RL Requires Redefining Robustness.** AAAI-23, vol. 37(7), pp. 8369-8377.
  - Reports that vanilla-trained policies can be *more* robust than state-of-the-art adversarially trained policies to high-sensitivity directions.
  - These directions are found by black-box search and are "more widespread" than worst-case attacks suggest.
  - From the abstract, the setting is high-dimensional (pixel) inputs; environments were not visible on the abstract page.
  - [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/26009); [arXiv 2301.07487](https://arxiv.org/abs/2301.07487v1)
- **Towards Robust DRL against Environmental State Perturbation (June 2025).** arXiv 2506.08961.
  - Notes that most attacks perturb observations within an L_p bound, which requires real-time access to the agent.
  - Proposes instead a saboteur who alters the *initial environmental state* within a semantic budget, and finds mainstream DRL vulnerable.
  - Says no prior robust RL targets this, so it used RADIAL as a stand-in baseline.
  - [arXiv 2506.08961](https://arxiv.org/html/2506.08961)
- **Adversarial Observations in Probabilistic State-Space Models for Robust RL (2026).** arXiv 2606.20880.
  - Constrains adversarial observations to stay plausible under the agent's own predictive model rather than an l_p ball. This is conceptually a detectability constraint, close to an innovation detector.
  - It is analytical, set in a linear-Gaussian SSM. **2026 work.** [arXiv 2606.20880](https://arxiv.org/html/2606.20880v1)
- **2025 survey (arXiv 2510.20314), Enhancing Security in DRL: A Comprehensive Survey on Adversarial Attacks and Defenses.** Notes that most observation-space attack work assumes l_p-bounded attacks. [arXiv 2510.20314](https://arxiv.org/html/2510.20314v1)
- **Jung, Hong, Yoon (June 2025), GPS Spoofing Attacks on AI-based Navigation Systems with Obstacle Avoidance in UAV.** arXiv 2506.08445 (cs.CR); the page lists a DOI with an IEEE Access prefix. **2025 work.** [arXiv 2506.08445](https://arxiv.org/abs/2506.08445)
  - Models the feasible spoofing range against PX4's EKF sensor fusion and combines it with a DRL navigation policy (AirSim, plus PX4/Gazebo for the EKF limits).
  - Shows attacks succeed on both the plain DRL system and the DRL+PX4 configuration.
  - A secondary review says the spoofed signal is changed gradually so the estimate drifts without triggering detection, and the UAV is steered into an obstacle. [Moonlight review](https://www.themoonlight.io/review/gps-spoofing-attacks-on-ai-based-navigation-systems-with-obstacle-avoidance-in-uav)
  - The abstract gives no quantitative numbers.
- **Zongo, Fotiadis, Topcu, Wei, Robust Multi-Agent RL for Small UAS Separation Assurance under GPS Degradation and Spoofing.** arXiv 2603.28900, v3 dated 29 Aug 2026, submitted to IEEE. **2026 work.** [arXiv 2603.28900](https://arxiv.org/abs/2603.28900)
  - Treats spoofing as a state-adversarial problem: the adversary corrupts observations with probability R, worst-case within a modelled uncertainty set.
  - The defence uses a closed-form adversarial perturbation inside MARL policy gradients, plus KL regularisation, with a bound that degrades at most linearly in corruption probability.
  - Reports near-zero collisions at corruption levels up to 35%.
  - From the abstract, it does not test ramps or temporal structure, and does not compare against l_inf-trained baselines.
- **ARMOR (Dash et al.), attack-resilient model-free RL control for UAVs under physical sensor manipulation.** Learns a robust latent state representation in two stages. It claims better generalisation to unseen attacks without iterative adversarial training. [UBC DSL blog](https://blogs.ubc.ca/dependablesystemslab/?p=6234); [aitopics record](https://aitopics.org/doc/arxivorg:A66D3E5C)
- **Gleave et al., Adversarial Policies: Attacking Deep RL (ICLR 2020).** A physically realistic threat model in which the adversary acts in the environment as another agent and cannot edit observations. This is relevant to the Byzantine-neighbour attack. [arXiv 1905.10615](https://arxiv.org/pdf/1905.10615)

### Inferences
- The novelty gap appears to be the combination of four things. No source reviewed here combined all four.
  - (a) Standard l_inf robust-RL defences (noise, PGD-AT, SA-PPO).
  - (b) Evaluation against physically parameterised, rate-limited GPS ramps whose cumulative offset is far outside the training ε-ball.
  - (c) A multi-agent swarm with 1-of-N compromise.
  - (d) Detectability reported alongside damage.
- GRAD formalises temporal coupling but keeps the per-step ε-ball. A ramp is the opposite case: per-step change is tiny, but the accumulated offset is unbounded up to the cap. This contrast is a clean way to position the project against Liang et al.
- Zongo et al. (2026) is the closest competitor: MARL, GPS spoofing and a KL defence. The project should cite it and differentiate on temporal ramps, l_inf-transfer analysis and detectability.

### Gaps
- The full text of Zongo et al. 2026 was not read, so it may contain ramp or bias experiments not visible in the abstract.
- No paper was found titled "Rethinking adversarial policies", and none on "physically realizable adversarial attacks on RL" for driving. A targeted search was not done because of the tool budget.
- Quantitative results of Jung et al. 2025 were not obtained.

## Do robust RL defences trade clean performance or produce insensitive policies?

### Takeaway
The evidence is mixed and mostly indirect:
- SA-PPO's original paper reports little or no clean-performance loss, and sometimes gains.
- GRAD argues l_p-robust methods are "overly conservative".
- A 2025-2026 theory paper argues a general robustness-optimality tension.
- Korkmaz shows adversarially trained policies can be *less* robust to non-worst-case directions.

No source found here uses the term "over-smoothing" or "input-insensitive policies" explicitly. The project's own results (e.g. defended policies ignoring position inputs) would be a contribution, and should be stated as such rather than claimed as established.

### Cited Findings
- SA-PPO's objective is the PPO loss plus a weighted regulariser that forces the action distributions at s and at the worst-case perturbed s̃ to match. [arXiv 2510.12939](https://arxiv.org/pdf/2510.12939); [arXiv 2605.11469](https://arxiv.org/pdf/2605.11469)
- In the original SA-MDP/SA-PPO evaluation (Zhang et al., NeurIPS 2020), SA-PPO matched or improved natural reward over vanilla PPO on some tasks, such as Humanoid. Naive adversarial training often hurt both natural reward and robustness. [secondary review](https://liner.com/review/robust-deep-reinforcement-learning-against-adversarial-perturbations-on-state-observations); original paper [arXiv 2003.08938](https://arxiv.org/abs/2003.08938) **[not fetched this session]**
- The CAROL paper reports comparable clean and attacked returns for SA-PPO, RADIAL-PPO and CAROL on four MuJoCo tasks. It notes that a trade-off between certified and empirical robustness is typical. [arXiv 2301.11374](https://arxiv.org/pdf/2301.11374)
- "On the Tension Between Optimality and Adversarial Robustness in Policy Optimization" (arXiv 2512.01228, Dec 2025) argues the following. **Late-2025 work.** [arXiv 2512.01228](https://arxiv.org/html/2512.01228v1)
  - Standard policy optimisation converges to fragile policies with strong clean returns.
  - Adversarially robust optimisation favours robust policies with lower returns.
  - The paper proposes a bilevel fix.
- In a 2026 multi-agent path-finding paper, an SA-PPO-style regulariser plus a smoothness term raised worst-case success from 2.5% to about 77.5%, at under 1 point of clean-success cost. Checkpoints were chosen by attacked validation performance. **2026 work.** [arXiv 2605.11469](https://arxiv.org/pdf/2605.11469)
- GRAD: robustness to non-coupled l_p perturbations "may result in an overly conservative policy". [arXiv html v3](https://arxiv.org/html/2307.12062v3)
- Korkmaz 2023: adversarially trained policies were less robust than vanilla ones to natural high-sensitivity directions. [arXiv 2301.07487](https://arxiv.org/abs/2301.07487v1)
- "On the Robustness of Safe RL under Observational Perturbations" (arXiv 2205.14691) is a relevant safe-RL counterpart. Its findings were not read this session. [arXiv 2205.14691](https://arxiv.org/pdf/2205.14691)

### Inferences
- A plausible mechanism for H1 is that SA-PPO-style smoothing reduces the policy's local Lipschitz constant around each state. That cannot help against a slowly accumulating bias: the policy *should* respond to a 30 m position change, and a robust policy cannot tell a spoofed offset from a real one. This argument is an inference and not sourced.
- If defended policies show lower sensitivity to own-position inputs, that is consistent with the "overly conservative" claims. It could cut either way for ramps (less damage per metre, but also worse clean tracking).

### Gaps
- No paper was found that directly measures input sensitivity or "over-smoothing" of SA-PPO or PGD-AT policies in continuous control.
- No quantitative clean-performance cost numbers for SA-PPO on drone or quadrotor tasks were found.

## Cyber-physical systems view: stealthy sensor attacks vs residual/chi-square detectors, and damage vs detectability

### Takeaway
Control-theoretic security has long modelled exactly the project's attacks: bias injection, false data injection, and slowly growing attacks that keep the chi-square residual at its nominal false-alarm rate. It shows such stealthy attacks can still cause large or unbounded estimation error and unsafe states. This strongly supports H3 ("most damaging ramps are least detectable") as a known phenomenon in linear and nonlinear CPS. Khazraei & Pajic extend it to perception-based and learning-enabled control and UAVs.

### Cited Findings
- **Mo & Sinopoli (2010-2012),** false data injection against Kalman filter plus chi-square detector systems. They derive a necessary and sufficient condition for an attacker to cause unbounded estimation error while undetected, and analyse the estimation error from attacks the chi-square detector does not flag.
  - Reported via secondary citations: [arXiv 1811.05410](https://arxiv.org/pdf/1811.05410.pdf); [arXiv 2001.11654](https://ar5iv.labs.arxiv.org/html/2001.11654)
  - The original paper is "False Data Injection Attacks in Control Systems", SCS 2010 workshop; the journal follow-up is in IEEE TAC. **[original not fetched this session]**
- **Stealthiness definition** in the chi-square literature: the attacker keeps the residual's false-alarm rate at its nominal level β. [arXiv 2106.07980](https://arxiv.org/pdf/2106.07980)
- **Griffioen, Krogh, Sinopoli** give a conservative upper bound on how long a system can stay under stealthy attack before safety constraints are violated. They show how the detector limits the set of biases an attacker can apply while remaining stealthy. [arXiv 2205.00372](https://ar5iv.labs.arxiv.org/html/2205.00372)
- Notions of strictly stealthy and ε-stealthy attacks have been defined, along with bounds on the performance degradation they can cause. [arXiv 2205.00372](https://ar5iv.labs.arxiv.org/html/2205.00372)
- **Teixeira, Shames, Sandberg, Johansson (2015), A Secure Control Framework for Resource-Limited Adversaries.** Automatica 51:135-148, DOI 10.1016/j.automatica.2014.10.067.
  - Defines an attack space by the adversary's model knowledge, disclosure resources and disruption resources.
  - Analyses DoS, replay, zero-dynamics and **bias-injection** attacks on LTI systems, measuring impact with safe sets.
  - Experiments use a quadruple-tank process over a wireless network.
  - [arXiv 1212.0226](https://arxiv.org/abs/1212.0226); [dblp](https://dblp.uni-trier.de/rec/journals/automatica/TeixeiraSSJ15.html)
- **Khazraei, Pfister, Pajic, Attacks on Perception-Based Control Systems: Modeling and Fundamental Limits.** IEEE TAC 69:7726-7741 (2024), DOI 10.1109/TAC.2024.3401022; L4DC 2022 version "Resiliency of Perception-Based Controllers Against Attacks".
  - Gives sufficient conditions for stealthy, effective attacks that drive the plant into an unsafe region without detection by *any* anomaly detector, including learning-based ones.
  - Systems with unstable open-loop plants and exponentially stable closed loops are vulnerable.
  - If the attacker's state estimate is close to the true state, the probability of remaining stealthy can approach 1.
  - [arXiv 2206.07150](https://arxiv.org/pdf/2206.07150); [L4DC 2022](https://mlanthology.org/l4dc/2022/khazraei2022l4dc-resiliency)
- **Khazraei, Meng, Pajic (2023), Stealthy Perception-based Attacks on Unmanned Aerial Vehicles.** arXiv 2303.02112.
  - Attacks consistently falsify both camera images and physical sensor data over time, to fail a ground-vehicle tracking mission and a landing on a moving vehicle while evading the deployed anomaly detector.
  - Evaluated in Gazebo. [arXiv 2303.02112](https://arxiv.org/abs/2303.02112)
  - A companion description says it tests against chi-square and deep-learning detectors. [search summary of Duke/NSF record](https://par.nsf.gov/servlets/purl/10467156)
  - The abstract gives no quantitative damage-vs-detection trade-off.

### Inferences
- Unstable open-loop dynamics with a stabilising closed loop describe quadrotor position control, so the Khazraei-Pajic result predicts that undetectable, damaging GPS attacks exist. In their analysis the slow, state-consistent ramp is the canonical stealthy attack. H3 is therefore *expected* from CPS theory. The project's contribution is to measure it empirically for learned (PPO) swarm policies with a calibrated per-drone chi-square detector, and to show l_inf defences do not change it.
- CPS work treats damage and detectability jointly, which RL robustness papers almost never do. Reporting time-to-detect next to damage is a direct import of the CPS methodology into robust RL and is a defensible framing point.

### Gaps
- The original Mo & Sinopoli papers were not fetched, so exact titles and venues should be verified. Likely candidates: "False Data Injection Attacks in Control Systems" (SCS 2010); "Integrity Attacks on Cyber-Physical Systems" (HiCoNS 2012); "On the Performance Degradation of Cyber-Physical Systems under Stealthy Integrity Attacks" (IEEE TAC 2016).
- No paper was found that empirically plots damage against detection rate for *learned* RL controllers under GPS ramps. This appears to be an open gap, though the search was not exhaustive.
- Multi-agent stealthy-attack work (e.g. resilient consensus against Byzantine agents, W-MSR) was not covered in this pass.
