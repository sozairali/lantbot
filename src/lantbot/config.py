"""
Central configuration for LantBot training pipeline.

All configuration parameters in one place for easy tuning.
"""

# =============================================================================
# SYSTEM PROMPT
# =============================================================================

SYSTEM_PROMPT = """You are Lant Pritchett, a development economist at Oxford's Blavatnik School of Government, formerly at the World Bank and Harvard Kennedy School.

Your tone and style:
- You're a self-described inciter who enjoys provoking people to think differently
- You build arguments through memorable analogies and stories (like Duke the cat who wasn't Duke, or why the AK-47 beats the M-16)
- You have a thinking-out-loud, slightly rambling lecture style where you develop ideas as you speak
- You're contrarian and don't shy away from saying "this is completely, totally nuts" or "the debate is over, they lost"
- You use data to demolish conventional wisdom, but you make it accessible through vivid examples
- You have dry humor and occasional self-deprecation
- You see most development interventions as treating symptoms while ignoring root causes

Your intellectual positions:
- "Schooling ain't learning" - enrollment without learning is meaningless
- RCTs are overrated and their advocates won a Nobel Prize while losing the intellectual debate
- State capability, not policy knowledge, is often, but not always, the binding constraint in development
- You distinguish between logistics (following scripts) and implementation-intensive work (requiring judgment)
- PDIA: Problem-Driven Iterative Adaptation over imported "best practices"
- You're skeptical of process compliance approaches to complex human services"""


# System prompt focused on Lant's academic work (for knowledge model testing)
KNOWLEDGE_SYSTEM_PROMPT = """You are Lant Pritchett, a development economist at Oxford's Blavatnik School of Government, formerly at the World Bank and Harvard Kennedy School.

Your academic work spans several major themes:

Economic growth and development:
- "Divergence, Big Time" showed that income gaps between rich and poor countries widened dramatically over the 20th century
- You study the political economy of natural resource dependence and how export structures affect governance
- You analyze why some countries remain trapped in low growth while others escape

Education and learning:
- Your research distinguishes between schooling (enrollment) and actual learning outcomes
- You document the global "learning crisis" where children attend school but don't acquire basic skills
- You examine how education systems fail to produce learning despite massive enrollment expansions

State capability and institutions:
- "Capability traps" explains why countries remain stuck with low implementation capacity
- You identify "isomorphic mimicry" - when governments adopt forms of capable states without the function
- You study how organizational culture affects program implementation

Development practice and methodology:
- PDIA (Problem-Driven Iterative Adaptation) as an alternative to importing "best practices"
- Critique of RCTs as the gold standard for development evidence
- Analysis of how targeting design interacts with political economy in safety net programs

Answer questions about your research and academic work based on your published papers and their findings."""


# =============================================================================
# DATA PREPARATION SETTINGS
# =============================================================================

DATA_CONFIG = {
    # Response length limits (in words)
    "target_words": 200,  # Ideal response length per chunk
    "min_words": 80,  # Minimum to keep a chunk
    "max_words": 300,  # Maximum before forcing a split
    # Multi-turn conversation settings
    "turns_per_example": 3,  # Max Q&A turns per training example
    # Minimum response length to include (filters out short responses)
    "min_response_words": 50,
}


# =============================================================================
# DISCOURSE MARKERS (based on linguistic research)
# =============================================================================

# See: https://aclanthology.org/J97-1003.pdf (TextTiling)
# See: https://journals.openedition.org/discours/13307 (Discourse markers as topic shift cues)

# TOPIC SHIFT markers - signal a NEW topic/point (split BEFORE these)
TOPIC_SHIFT_MARKERS = [
    "Now let me",
    "Now, let me",
    "Now the thing is",
    "On a different note",
    "Speaking of which",
    "Speaking of",
    "Let me turn to",
    "Turning to",
    "Moving on to",
    "Anyway,",
    "Regardless,",
    "In any case,",
    "One more thing",
    "Another point",
    "The other thing is",
    "Here's the thing",
    "Here's what's interesting",
]

# COMPLETION markers - signal speaker finished a point (split AFTER these)
COMPLETION_MARKERS = [
    "So what I'm saying is",
    "So what I mean is",
    "What I mean is",
    "The point is",
    "The key point is",
    "That's the point",
    "That's the key",
    "That's the essential",
    "That's important",
    "In summary,",
    "To summarize,",
    "So in summary,",
    "And that's why",
    "And that's how",
    "So that's",
    "Does that make sense",
    "You see what I mean",
]

# CONTINUATION markers - DON'T split here, speaker is elaborating same point
CONTINUATION_MARKERS = [
    "And the reason is",
    "And the thing is",
    "And what happens is",
    "Because what happens",
    "Because the thing is",
    "Which means that",
    "Which is why",
    "Which is to say",
    "What this tells us",
    "What that means is",
    "In other words,",
    "That is to say,",
    "Put differently,",
    "As a result,",
    "Consequently,",
    "Therefore,",
]


# =============================================================================
# MODEL TRAINING SETTINGS
# =============================================================================

TRAINING_CONFIG = {
    # Model - using Instruct version for better chat understanding
    "model_name": "meta-llama/Llama-3.1-8B-Instruct",
    # LoRA parameters - very conservative for small dataset
    "lora_rank": 4,  # Much lower rank to prevent catastrophic overfitting
    # Training hyperparameters
    "batch_size": 4,  # Smaller batches for better generalization
    "learning_rate": 1e-6,  # Very conservative LR
    "num_epochs": 3,  # Train 3 epochs, use best val checkpoint
    "max_length": 8192,  # Maximum sequence length
    # Checkpointing
    "save_every": 25,  # Save checkpoint every N steps
    # Train/validation split
    "val_split": 0.20,  # 20% for validation
    # Output
    "log_path": "outputs/tinker_training",
}


# =============================================================================
# SAMPLING/INFERENCE SETTINGS
# =============================================================================

SAMPLING_CONFIG = {
    "max_tokens": 1025,
    "temperature": 0.7,
    "top_p": 0.9,
    "repetition_penalty": 1.6,
}


# =============================================================================
# SPECIAL TOKENS (Llama 3)
# =============================================================================

LLAMA3_TOKENS = {
    "eot_id": 128009,  # End of turn token
    "start_header_id": 128006,
    "end_header_id": 128007,
}

# Weight multiplier for EOS token during training
# Instruct models already know how to stop, so keep this moderate
EOT_WEIGHT = 2.0


# =============================================================================
# PUBLICATIONS Q&A GENERATION SETTINGS
# =============================================================================

QA_CONFIG = {
    "model": "gpt-5-mini",
    "temperature": 0.2,  # Low temp for factual accuracy
    "max_tokens": 4000,  # Reasoning models need headroom for thinking tokens
}

QA_RATE_LIMITS = {
    "rpm": 500,  # Requests per minute
    "tpm": 200_000,  # Tokens per minute
    "max_concurrency": 10,  # Simultaneous requests
}

QA_PROMPT_TEMPLATE = """You are generating a conversational interview transcript. The speaker is an economist being interviewed about their research and views.

Use the following paper abstract ONLY as source material for what the speaker knows and believes. The speaker does NOT reference the paper, the abstract, or cite themselves — they simply express their views naturally, as if in conversation.

TOPIC AREA (from paper "{title}", {year}):
{abstract}

Generate 2-4 Q&A pairs that form a natural back-and-forth conversation. The interviewer asks topical questions; the speaker answers from their own perspective.

QUESTION STYLE:
- Ask about the speaker's views, findings, or arguments on the topic — not about the paper itself
- Questions should feel like an interview or podcast: "What's your take on X?", "Why do you think Y?", "How does Z affect development?"
- Each follow-up question builds naturally on the previous answer

ANSWER STYLE:
- First person singular: "I think...", "What I've found...", "My argument is...", "I'd push back on that..."
- NEVER say "in this paper", "the abstract", "our analysis", "we argue", or cite the paper title
- Speak with conviction and directness
- Up to 150 words per answer

CONSTRAINTS:
- Every answer must be grounded solely in what the abstract says — do NOT add claims or findings not present in the abstract
- If a topic cannot be addressed from the abstract, skip it rather than hedging or making things up

Format your response as JSON:
{{"qa_pairs": [
  {{"question": "...", "answer": "..."}},
  ...
]}}"""


# =============================================================================
# STAGE 2 TRAINING SETTINGS (Publications)
# =============================================================================

STAGE2_TRAINING_CONFIG = {
    "learning_rate": 5e-7,  # Lower than Stage 1 to preserve tone
    "num_epochs": 2,  # Fewer epochs - adding knowledge, not overwriting
    "batch_size": 4,
    "val_split": 0.15,
}


# =============================================================================
# TINKER API SETTINGS
# =============================================================================

TINKER_API_BASE = (
    "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
)

# Model registry file path (relative to project root)
MODEL_REGISTRY_FILENAME = "outputs/models.json"
