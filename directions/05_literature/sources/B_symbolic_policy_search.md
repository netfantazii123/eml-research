# Cluster B: Direct symbolic / GP policy search for RL and control, and evolutionary Tetris

Literature search done 2026-12-31. Each source was opened with WebFetch unless it is marked otherwise. "Abstract-only" means only the landing page or abstract was readable, not the full text. Numbers are given only where the fetched page stated them.

---

## 1. Direct symbolic / GP policy search

### 1.1 Hein, Udluft, Runkler (2018), GPRL
- **Citation:** D. Hein, S. Udluft, T. A. Runkler, "Interpretable policies for reinforcement learning by genetic programming," *Engineering Applications of Artificial Intelligence* 76:158–169, 2018. DOI 10.1016/j.engappai.2018.09.007. arXiv:1712.04170.
- **URL:** https://arxiv.org/abs/1712.04170 ; https://gpbib.cs.ucl.ac.uk/gp-html/HEIN2018158.html
- **Opened:** abstract-only (arXiv abstract plus GP-bibliography entry).
- **What it does:** GPRL evolves algebraic policy equations with GP. Fitness is the return in a *learned world model* built from batch trajectory data (model-based batch RL). Benchmarks are mountain car, cart-pole balancing and the Siemens "industrial benchmark". GPRL is compared with a baseline that uses GP symbolic regression to *imitate* a well-performing but non-interpretable policy, and GPRL is reported superior to it.
- **Relevance:** **Threatens novelty / key prior work.** This is the closest published form of the thesis's central finding: direct search on return beats symbolic regression to a teacher's actions. It differs from the thesis in that GPRL scores formulas in a learned model, while the thesis scores them in the real simulator. GPRL also uses neither a warm start from the teacher nor game domains such as Tetris.

### 1.2 Landajuela et al. (2021), Deep Symbolic Policy (DSP)
- **Citation:** M. Landajuela, B. K. Petersen, S. Kim, C. P. Santiago, R. Glatt, N. Mundhenk, J. F. Pettit, D. Faissol, "Discovering symbolic policies with deep reinforcement learning," *ICML 2021*, PMLR 139:5979–5989.
- **URL:** https://proceedings.mlr.press/v139/landajuela21a.html ; full text: https://scispace.com/pdf/discovering-symbolic-policies-with-deep-reinforcement-1z7u1yzspg.pdf
- **Opened:** yes (abstract page and full-text PDF).
- **What it does:** An autoregressive RNN generates expression trees and is trained with a risk-seeking policy gradient on episodic reward, so it searches directly for symbolic policies. The **anchoring** procedure handles multi-dimensional actions. Action dimensions are learned one round at a time. In round *i*, actions 1..i−1 come from the symbolic policies already fixed, and actions i+1..n come from a pre-trained neural "anchor". The anchor is removed step by step, which the authors call a "ladder". There are 8 environments: CartPole, MountainCar, Pendulum, InvertedDoublePendulum, InvertedPendulumSwingup, LunarLander, Hopper and BipedalWalker. DSP has the best average rank (2.63) and normalized reward (0.96) against 7 DRL algorithms. It is not the top scorer everywhere; TRPO is higher on Hopper, for example.
- **Key comparison:** A **Regression baseline** fits deep symbolic regression to the actions of the best pre-trained policy. The paper calls its results "catastrophic" everywhere except MountainCar. Examples: CartPole 211.82 vs DSP 999.59, and Pendulum −1206.9 vs −160.5. The authors attribute this to an objective mismatch: regression minimizes prediction error, not reward.
- **Relevance:** **Threatens novelty / strongest baseline to cite.** It already shows that "distilling by regression is much worse than direct symbolic search" on standard control tasks. It also already uses the oracle as scaffolding (anchoring) rather than as a regression target, which is close to the thesis's oracle warm start. The thesis should present its DATA→GAME result as a confirmation and extension of DSP and GPRL (to Tetris, Flappy Bird and custom tasks, with a GA/GP search engine and a no-oracle ablation), not as a new discovery.

### 1.3 Videau, Leite, Teytaud, Schoenauer (2022)
- **Citation:** M. Videau, A. Leite, O. Teytaud, M. Schoenauer, "Multi-objective Genetic Programming for Explainable Reinforcement Learning," *EuroGP 2022*, LNCS 13223, pp. 278–293. DOI 10.1007/978-3-031-02056-8_18.
- **URL:** https://link.springer.com/10.1007/978-3-031-02056-8_18
- **Opened:** abstract-only (Springer page).
- **What it does:** Uses GP to build symbolic controllers for RL control problems. The abstract reports them competitive with deep RL, especially when rewards are delayed, while being "orders of magnitude lighter" and easier to understand.
- **Relevance:** **Background / threatens novelty** of the general claim that GP symbolic controllers can compete with DRL on control tasks. Cite it as a direct GP-on-reward precedent.

### 1.4 Wilson, Cussat-Blanc, Luga, Miller (2018), CGP for Atari
- **Citation:** D. G. Wilson, S. Cussat-Blanc, H. Luga, J. F. Miller, "Evolving simple programs for playing Atari games," GECCO 2018. arXiv:1806.05695.
- **URL:** https://arxiv.org/abs/1806.05695
- **Opened:** abstract-only.
- **What it does:** Mixed-type Cartesian GP with matrix and image-processing functions evolves Atari controllers directly on game score. The programs are small, and many are competitive with state-of-the-art methods with less training time. Analysis of the best individuals reveals simple strategies.
- **Relevance:** **Background / precedent** for "evolution directly on game score gives tiny competitive programs". It works from pixels, whereas the thesis uses hand-made features.

### 1.5 Kelly & Heywood (2018), Tangled Program Graphs
- **Citation:** S. Kelly, M. Heywood, "Emergent Tangled Program Graphs in Multi-Task Learning," *IJCAI 2018*, pp. 5294–5298. DOI 10.24963/ijcai.2018/740.
- **URL:** https://ijcai.org/proceedings/2018/740.md
- **Opened:** yes.
- **What it does:** GP programs self-organize into teams and multi-team graphs (TPG). A single TPG policy plays 3 Atari games. The best single-task policies exceed DQN in all 6 games tested. The multi-task policies beat DQN on Centipede, Frostbite and Ms. Pac-Man, but trail it on Asteroids, Battle Zone and Zaxxon. A decision costs about 588–1,244 instructions, with no GPU.
- **Relevance:** **Background.** It supports the compute and deployment argument for evolved programs (cheap inference). It is not a formula-based method.

### 1.6 Koza & Keane (1990), GP control strategies
- **Citation:** J. R. Koza, M. A. Keane, "Cart centering and broom balancing by genetically breeding populations of control strategy programs," *Proc. IJCNN* 1990, vol. I, pp. 198–201.
- **URL:** https://gpbib.cs.ucl.ac.uk/gp-html/Koza_1990_cartGP.html
- **Opened:** abstract-only (GP-bibliography).
- **What it does:** GP breeds programs over state variables (arithmetic, conditionals, math functions) that implement time-optimal bang-bang control for cart centering and broom balancing.
- **Relevance:** **Background (historical root).** Evolving analytic controllers directly on task performance has been done since 1990, so it cannot be claimed as new.

### 1.7 Kubalík, Derner, Žegklitz, Babuška (2021)
- **Citation:** J. Kubalík, E. Derner, J. Žegklitz, R. Babuška, "Symbolic Regression Methods for Reinforcement Learning," *IEEE Access*, 2021. DOI 10.1109/ACCESS.2021.3119000. arXiv:1903.09688.
- **URL:** https://arxiv.org/abs/1903.09688
- **Opened:** abstract-only.
- **What it does:** Uses symbolic regression to build analytic value functions. It proposes symbolic value iteration, symbolic policy iteration and a direct Bellman-equation solution, all model-based and offline. Tasks are velocity control with friction, 1- and 2-link pendulum swing-up and magnetic manipulation. The approach beat a neural-network-based approach.
- **Relevance:** **Background / alternative route.** It is symbolic *value functions* rather than policies. Its pendulum swing-up task overlaps with the thesis's swing-up task and is useful for comparison.

### 1.8 Verma et al. (2018), PIRL / NDPS
- **Citation:** A. Verma, V. Murali, R. Singh, P. Kohli, S. Chaudhuri, "Programmatically Interpretable Reinforcement Learning," ICML 2018. arXiv:1804.02477.
- **URL:** https://arxiv.org/abs/1804.02477
- **Opened:** abstract-only.
- **What it does:** Policies are written in a domain-specific language. Neurally Directed Program Search trains a DRL oracle, then searches for programs close to it, with the oracle guiding the search. It was tested on TORCS car racing. The programs are smoother and transfer better than the DRL policy.
- **Relevance:** **Threatens novelty** of the "oracle-guided program search" idea, the thesis's DATA phase plus local search. It is a direct precedent for the full pipeline; the thesis's no-oracle ablation is what sets it apart.

### 1.9 Marton et al. (2024), SYMPOL
- **Citation:** S. Marton, F. Vogt, C. Bartelt, T. Grams, S. Lüdtke, H. Stuckenschmidt, "SYMPOL: Symbolic Tree-Based On-Policy Reinforcement Learning," arXiv:2408.08761 (2024).
- **URL:** https://arxiv.org/html/2408.08761v1
- **Opened:** yes.
- **What it does:** Trains axis-aligned decision-tree policies end to end with PPO. It argues that post-hoc distillation of a trained policy into a tree loses information. In Table 3, Cohen's d between validation and test reward is −0.019 for SYMPOL, versus 2.5–3.4 for distillation baselines (SA-DT, D-SDT).
- **Relevance:** **Supports** the thesis's observation that optimizing the interpretable policy directly beats distilling it, here in the decision-tree family.

### 1.10 Eberhardinger, Rupp, Maucher, Maghsudi (2024)
- **Citation:** M. Eberhardinger et al., "Unveiling the Decision-Making Process in Reinforcement Learning with Genetic Programming," arXiv:2407.14714 (2024).
- **URL:** https://arxiv.org/pdf/2407.14714
- **Opened:** yes.
- **What it does:** GP imitates a trained RL agent's state-action pairs in a grid-world maze, using a typed DSL with library learning. Fitness is imitation accuracy, not reward. It is much faster than DreamCoder and LLM-based synthesizers.
- **Relevance:** **Background.** It is an example of the pure "imitation" paradigm, i.e. the thesis's DATA phase alone, with no comparison to reward-based search.

### 1.11 Dhar, Fong, Motani (2026), teacher-student smoothness in GP distillation
- **Citation:** S. Dhar, K. S. Fong, M. Motani, "Teaching the Teacher: The Role of Teacher-Student Smoothness Alignment in Genetic Programming-based Symbolic Distillation," *GECCO '26*. DOI 10.1145/3795095.3805148. arXiv:2507.22767.
- **URL:** https://arxiv.org/html/2507.22767
- **Opened:** yes.
- **What it does:** Argues that GP symbolic distillation of neural networks fails because neural teachers are "spiky" (high Jacobian norm). Penalizing the teacher's Jacobian or Lipschitz constant gives significantly better symbolic students (R² +0.053, Wilcoxon p ≈ 4.8e-7, 20 datasets × 50 trials). It covers supervised regression only.
- **Relevance:** **Supports / explains** (inference) why the DATA phase adds little. A PPO or GA-MLP oracle's action map may be irregular and hard for small formulas to fit. This suggests an experiment for the thesis: a smoothness-regularized oracle as a warm start.

---

## 2. LLM-guided and GPU-accelerated policy search (recent)

### 2.1 Guo, Li, Feng, Zhang (2026), Code Evolution for Control
- **Citation:** P. Guo, C. Li, Y. Feng, C. Zhang, "Code Evolution for Control: Synthesizing Policies via LLM-Driven Evolutionary Search," arXiv:2601.06845.
- **URL:** https://arxiv.org/html/2601.06845
- **Opened:** yes.
- **What it does:** An LLM acts as the mutation/crossover operator over Python policy functions (FunSearch, EoH, EvoEngineer), with fitness equal to episode reward. The only task is LunarLander-v3. Results: PPO 214 reward / 60% success; EvoEngineer+ 143.6 / 70% (~200 LLM calls, 59 lines of code); FunSearch 9.1 / 22%. It does not compare with GP. Variance is not reported for the best row.
- **Relevance:** **Background / competing paradigm.** It offers the thesis a contrast: a cheap GA over a fixed operator basis versus an expensive LLM-driven code search. It also shows that the field is weak on statistics (one task, missing standard deviations), so honest all-seeds statistics are a fair contribution.

### 2.2 Hu et al. (2025), MLES
- **Citation:** Q. Hu, X. Tong, M. Yuan, F. Liu, Z. Lu, Q. Zhang, "Multimodal LLM-assisted Evolutionary Search for Programmatic Control Policies," arXiv:2508.05433 (2025).
- **URL:** https://arxiv.org/abs/2508.05433v1
- **Opened:** abstract-only.
- **What it does:** A multimodal LLM generates programmatic policies inside an evolutionary search and uses visual feedback on behaviour. It is comparable to PPO on two control tasks.
- **Relevance:** **Background** (the LLM-based alternative to GP).

### 2.3 de Vries, Keemink, van Gerven (2025), Kozax
- **Citation:** S. de Vries, S. W. Keemink, M. A. J. van Gerven, "Kozax: Flexible and Scalable Genetic Programming in JAX," arXiv:2502.03047 (2025).
- **URL:** https://arxiv.org/abs/2502.03047
- **Opened:** abstract-only.
- **What it does:** A JAX/GPU genetic-programming library with constant optimization, custom operators and multi-tree evolution. One of its demonstrations evolves a control policy.
- **Relevance:** **Background / tooling.** A possible engine for scaling the GAME phase. It shows that GPU-accelerated symbolic policy evolution is now standard tooling, so it cannot be claimed as new.

### 2.4 Zolman, Lagemann, Fasel, Kutz, Brunton (2024/2025), SINDy-RL
- **Citation:** N. Zolman, C. Lagemann, U. Fasel, J. N. Kutz, S. L. Brunton, "SINDy-RL: Interpretable and Efficient Model-Based Reinforcement Learning," arXiv:2403.09110. DOI 10.1038/s41467-025-65738-4 (inference: the DOI prefix points to *Nature Communications*; the fetched page does not name the journal).
- **URL:** https://arxiv.org/abs/2403.09110v2
- **Opened:** abstract-only.
- **What it does:** Uses SINDy sparse dictionary models for the dynamics, the reward and the policy. Performance is comparable to DRL with far fewer environment interactions, and the policy is "orders of magnitude smaller" than a DRL policy. The abstract explicitly mentions embedded-system cost. Tasks are benchmark control and 3D airfoil gust mitigation.
- **Relevance:** **Background / partial threat** to the "tiny policy for embedded use" motivation. It is sparse regression, not GP, and it does not deploy on a microcontroller (per the abstract).

### 2.5 Salimans, Ho, Chen, Sidor, Sutskever (2017), Evolution Strategies
- **Citation:** T. Salimans et al., "Evolution Strategies as a Scalable Alternative to Reinforcement Learning," arXiv:1703.03864 (2017).
- **URL:** https://arxiv.org/abs/1703.03864v2
- **Opened:** abstract-only.
- **What it does:** Black-box ES is competitive with policy-gradient and Q-learning methods on MuJoCo and Atari and scales to more than 1,000 workers. It is invariant to action frequency and delayed reward and needs no discounting or value function.
- **Relevance:** **Background.** It justifies optimizing directly on episode return (the GAME phase) as a legitimate RL method, not a hack.

### 2.6 Lin et al. (2024), Evolutionary RL survey
- **Citation:** Y. Lin, F. Lin, G. Cai, H. Chen, L. Zou, P. Wu, "Evolutionary Reinforcement Learning: A Systematic Review and Future Directions," arXiv:2402.13296 (2024).
- **URL:** https://arxiv.org/pdf/2402.13296
- **Opened:** yes (the first 100k characters).
- **What it does:** Surveys EA+RL. Its GP section covers GPRL (interpretable policy equations), GP feature discovery, GP sim-to-real, GP-evolved DQN losses and multi-task GP (Kelly).
- **Relevance:** **Background / survey to cite** for positioning.

---

## 3. Evolutionary / policy-search Tetris

### 3.1 Algorta & Şimşek (2019), Tetris in ML review
- **Citation:** S. Algorta, Ö. Şimşek, "The Game of Tetris in Machine Learning," arXiv:1905.01652 (ICML 2017 Video Games & ML workshop).
- **URL:** https://arxiv.org/pdf/1905.01652
- **Opened:** yes (full text).
- **Key content (numbers as stated in the review):**
  - Placement-based actions are standard: a state is the board plus the current piece, and an action is a rotation/translation placement (median 17 per piece).
  - Feature sets:
    - Dellacherie (6 features): holes, landing height, row and column transitions, cumulative wells, eroded cells.
    - Bertsekas (21 features).
  - Results in lines cleared:

    | Controller | Method | Lines cleared |
    |---|---|---|
    | Bertsekas & Tsitsiklis | — | ≈2,800 |
    | Dellacherie | hand-tuned | ≈660,000 |
    | Szita & Lőrincz 2006 | noisy cross-entropy | ≈350,000 (Table 1: 348,895) |
    | Thiery & Scherrer, BCTS | CE + extra features | ≈35,000,000 |
    | Boumaza 2009 | CMA-ES | ≈35,000,000, weights close to Dellacherie's |
    | Gabillon et al. 2013 | CBMPI | ≈51,000,000 |
- **Relevance:** **Critical baseline / threatens novelty.** Linear evaluation functions over placement features found by evolutionary policy search are a solved, well-known recipe that reaches millions of lines. (Inference) The thesis's 305–328 lines must be put in context: is the episode capped, the board smaller or the rules different? Also, how does a linear weighted sum of Dellacherie features compare with the evolved formula on the same simulator? A CE or CMA-ES linear baseline on the thesis's own Tetris is strongly recommended.

### 3.2 Szita & Lőrincz (2006)
- **Citation:** I. Szita, A. Lőrincz, "Learning Tetris using the noisy cross-entropy method," *Neural Computation* 18(12):2936–2941, 2006.
- **URL:** https://www.cs.utexas.edu/~shivaram/readings/b2hd-SzitaLorincz2006.html
- **Opened:** citation page only; its numbers come from the Algorta & Şimşek review (3.1).
- **Relevance:** **Baseline.** Cross-entropy search over linear feature weights; the classic "direct policy search beats ADP on Tetris".

### 3.3 Thiery & Scherrer (2009/2010)
- **Citation:** C. Thiery, B. Scherrer, "Building Controllers for Tetris," *ICGA Journal* 32(1):3–11, 2009 (the bibliography page lists March 2010).
- **URL:** https://cs.utexas.edu/~shivaram/readings/b2hd-ThierryScherrer2010-a.html
- **Opened:** citation page only (the HAL full text was blocked by a bot check); its content comes from review 3.1.
- **Relevance:** **Baseline.** BCTS feature set and its results, and a discussion of how evaluation conditions change reported Tetris scores.

### 3.4 Boumaza (2009)
- **Citation:** A. Boumaza, "On the Evolution of Artificial Tetris Players," *IEEE CIG 2009*, pp. 387–393.
- **URL:** https://www.cs.utexas.edu/~shivaram/readings/b2hd-Boumaza2009.html
- **Opened:** citation page only; its content comes from review 3.1.
- **Relevance:** **Baseline.** CMA-ES on feature weights, the closest analogue to a GA that evolves a placement scorer.

### 3.5 Gabillon, Ghavamzadeh, Scherrer (2013)
- **Citation:** V. Gabillon, M. Ghavamzadeh, B. Scherrer, "Approximate Dynamic Programming Finally Performs Well in the Game of Tetris," *NIPS 2013*.
- **URL:** https://papers.neurips.cc/paper_files/paper/2013/hash/7504adad8bb96320eb3afdd4df6e1f60-Abstract.html
- **Opened:** abstract-only.
- **What it does:** Conjectures that good Tetris *policies* are easier to represent than their *value functions*. CBMPI (classification-based policy iteration) matches CE on 10×20 boards with about 10× fewer samples, and holds the best results on 10×10 and 10×20.
- **Relevance:** **Background / supports** (inference) the thesis's observation that a formula searched directly on score can exceed the oracle. A small policy scorer can be good even when the network the oracle learned is poor.

---

## 4. Already well established (cannot be claimed as new)
1. Evolving analytic/symbolic controllers directly on task return: Koza 1990 onward, GPRL, Videau 2022, CGP-Atari, TPG.
2. Direct reward-based symbolic search **beats** symbolic regression to a teacher's actions: GPRL (vs an SR-imitation baseline) and DSP (Regression baseline "catastrophic"). SYMPOL says the same for decision trees.
3. Using a pre-trained neural policy as scaffolding or oracle for symbolic or programmatic search: DSP anchoring and PIRL/NDPS.
4. Symbolic policies are orders of magnitude smaller than DRL policies and competitive on classic control: DSP, Videau, SINDy-RL.
5. Placement-based Tetris with an evaluation function over hand features, optimized by CE, CMA-ES or GA, reaches 10^5–10^7 lines. Policy search beats value-based ADP on Tetris.
6. LLM-driven program evolution for control (FunSearch/EoH-style) and GPU/JAX GP tooling exist.

## 5. Gaps the thesis could plausibly claim
(All items are inferences from what the opened sources cover.)
1. **A controlled no-oracle vs oracle-warm-start ablation across several tasks.** DSP and GPRL compare against *regression* baselines, but neither reports "same GAME-phase search from random trees vs seeded from the distilled oracle formula". The thesis finding is that the warm start helps only on the hardest task (63% vs 44%) and not on Tetris (305 vs 328). That is a specific, honest, useful result.
2. **A student far surpassing a weak teacher**, quantified: the Tetris formula clears about 2× the lines of its PPO/GA-MLP oracle (328/305 vs 154). DSP does not report anchor-vs-student scores. Combined with the Dhar et al. smoothness argument, the thesis can analyze *why* imitation is the bottleneck.
3. **One pipeline across heterogeneous domains:** a placement-scoring game (Tetris), a timing game (Flappy Bird) and 4 continuous/discrete control tasks. The prior work is either classic control only (DSP, GPRL) or Tetris with linear weights only.
4. **Nonlinear evolved Tetris formulas vs the classic linear-weight baselines (CE/CMA-ES on Dellacherie/BCTS features) on the same simulator.** This is open and testable, and should be run so the Tetris numbers can be read in context.
5. **An operator-basis comparison** (e.g. an EML-style basis vs a standard +,−,×,/,sin,… basis) for policy search. This was not addressed in the opened sources.
6. **Honest all-seeds statistics:** reporting every seed (median and IQR, Wilcoxon) instead of the best run. Recent LLM-search work (Guo et al.) reports single tasks and omits variance.
7. **Real microcontroller deployment** with measured flash/RAM/latency. SINDy-RL, DSP and Videau only *claim* small size; none of the opened sources reports MCU measurements.

## Sources not reached
- Hein et al. full text, so GPRL's numeric results were not read.
- Szita & Lőrincz, Thiery & Scherrer and Boumaza full texts: HAL was bot-blocked and the cs.utexas pages carry citations only. Their numbers come from the Algorta & Şimşek review.
- Kubalík et al. Hein-style policy-direct follow-ups were not searched separately.
