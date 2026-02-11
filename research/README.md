# Research Plan: Quantifying Persona Suppression in Multi-LoRA Composition

## 1. Objective
To investigate the "Feature Suppression" phenomenon when composing a low-rank Style adapter with a high-density Substance adapter. We aim to measure if "Substance" (technical abstracts) diminishes the "Style" (persona-driven analogies and tone).

## 2. Model Architecture
* **Base Model:** [Specify Model, e.g., Mistral-7B-v0.3 or Llama-3-8B]
* **Adapter A ($LoRA_{style}$):** * **Rank ($r$):** 4
    * **Target:** Tone, cadence, and analogical style of "The Professor."
* **Adapter B ($LoRA_{substance}$):** * **Rank ($r$):** 32-64 (Higher rank to accommodate high-density factual abstracts).
    * **Composition:** Sequential or Parallel stacking ($Base + LoRA_{style} + LoRA_{substance}$).

---

## 3. Methodology: Dual-Layer Evaluation

### Phase I: Macro-Statistical Analysis (KL Divergence)
Using $D_{KL}$ to monitor "Tone-Loss" at the vocabulary level.
* **Setup:** Compare $Q$ ($Base + LoRA_{style}$) against $P$ ($Base + LoRA_{style} + LoRA_{substance}$).
* **Process:** * Implement **Teacher Forcing** using a validation set of original Professor transcripts.
    * Apply a **Syntactic Mask** to ignore technical nouns and focus on "style-carrying" tokens (conjunctions, adverbs, transition phrases).
* **Metric:** $$D_{KL}(P \parallel Q) = \sum p(x) \log\left(\frac{p(x)}{q(x)}\right)$$

### Phase II: Mechanistic Interpretability (Sparse Autoencoders)
Using SAEs to identify if the "Analogy Circuits" are being deactivated by the Substance adapter.
* **Extraction Point:** Residual stream of the mid-to-late layers (e.g., Layer 24/32).
* **SAE Training:**
    * Train **SAE_Style** on activations from the Style-only model.
    * Train **SAE_Composed** on activations from the Dual-LoRA model.
* **Feature Alignment:** * Use **Maximum Cosine Similarity** to pair features across both SAEs.
    * Identify "Analogy Nodes" (nodes that fire on figurative language).
    * **Hypothesis:** A decrease in activation density or "dead nodes" in SAE_Composed for paired analogy features indicates persona suppression.

---

## 4. Implementation Checklist (Target for AI Coding Tool)
- [ ] Script to merge/load multiple LoRAs using `peft`.
- [ ] Forward pass function with `torch.no_grad()` to extract Logits.
- [ ] KL Divergence function with per-token masking logic.
- [ ] Activation extractor using `PyTorch` hooks for SAE training.
- [ ] Feature mapping script to compare latent nodes between SAE A and SAE B.

---

## 5. Success Criteria
1.  **Transparency:** $D_{KL}$ remains low on "Syntactic Mask" tokens while increasing only on "Substance" tokens.
2.  **Circuit Preservation:** High cosine similarity and consistent firing patterns between "Analogy Features" in both SAE models.
3.  **Qualitative Validation:** The model maintains "Controversial Analogies" even when discussing technical abstracts.