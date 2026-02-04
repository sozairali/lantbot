"""
Prepare training data from Lant Pritchett transcripts for Tinker fine-tuning.

Converts diarized transcripts into multi-turn conversations with:
- Shorter response chunks (150-250 words)
- Natural split points (sentence boundaries, topic transitions)
- Follow-up questions that create conversational flow
"""

import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

from lantbot.config import (
    SYSTEM_PROMPT,
    DATA_CONFIG,
    TOPIC_SHIFT_MARKERS,
    COMPLETION_MARKERS,
    CONTINUATION_MARKERS,
)
from lantbot.utils.youtube import get_project_root


def get_paths():
    """Get project paths for data preparation."""
    project_root = get_project_root()
    return {
        "raw_dir": project_root / "data" / "raw",
        "output_dir": project_root / "data" / "processed",
        "speaker_mapping": project_root / "data" / "speaker_mapping.json",
        "env_file": project_root / ".env",
    }


# Unpack data config
TARGET_WORDS = DATA_CONFIG["target_words"]
MIN_WORDS = DATA_CONFIG["min_words"]
MAX_WORDS = DATA_CONFIG["max_words"]
TURNS_PER_EXAMPLE = DATA_CONFIG["turns_per_example"]
MIN_RESPONSE_WORDS = DATA_CONFIG["min_response_words"]


def load_speaker_mapping(speaker_mapping_path: Path) -> Dict:
    """Load the speaker mapping that identifies which speaker is Lant in each video."""
    if not speaker_mapping_path.exists():
        print(f"WARNING: {speaker_mapping_path} not found")
        return {}
    with open(speaker_mapping_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_transcript(path: Path) -> Dict:
    """Load a transcript JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clean_text(text: str) -> str:
    """Clean text: normalize whitespace, light disfluency removal."""
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Remove excessive filler words (keep some for natural speech)
    text = re.sub(r"\b(um|uh)\s+(um|uh)\s+", "", text, flags=re.IGNORECASE)
    # Clean up repeated words: "the the" -> "the"
    text = re.sub(r"\b(\w+)\s+\1\b", r"\1", text, flags=re.IGNORECASE)
    return text


def merge_turns(segments: List[Dict], lant_speaker_id: str) -> List[Dict]:
    """Merge consecutive segments from the same speaker into turns."""
    if not segments:
        return []

    turns = []
    current_role = None
    current_texts = []

    for seg in segments:
        speaker = seg.get("speaker", "UNKNOWN")
        text = seg.get("text", "").strip()
        if not text:
            continue

        role = "lant" if speaker == lant_speaker_id else "other"

        if role != current_role:
            if current_texts:
                turns.append({"role": current_role, "text": " ".join(current_texts)})
            current_role = role
            current_texts = [text]
        else:
            current_texts.append(text)

    if current_texts:
        turns.append({"role": current_role, "text": " ".join(current_texts)})

    return turns


def find_natural_split_point(text: str, target_pos: int) -> int:
    """
    Find the best natural split point near target_pos using discourse analysis.

    Priority:
    1. Avoid splitting during continuation markers (speaker elaborating)
    2. Split AFTER completion markers (speaker finished a point)
    3. Split BEFORE topic shift markers (new topic starting)
    4. Fall back to sentence boundaries
    """
    search_start = max(0, target_pos - 150)
    search_end = min(len(text), target_pos + 150)
    search_region = text[search_start:search_end]
    search_region_lower = search_region.lower()

    # First, check if we'd be splitting in a continuation - avoid this
    for marker in CONTINUATION_MARKERS:
        marker_lower = marker.lower()
        idx = search_region_lower.find(marker_lower)
        if idx != -1:
            # Found continuation marker - move past it to avoid splitting here
            marker_end = search_start + idx + len(marker)
            # Find next sentence end after the continuation
            rest = text[marker_end:]
            next_sent = re.search(r"[.!?]\s+", rest)
            if next_sent:
                return marker_end + next_sent.end()

    # Look for completion markers - split AFTER these (point is complete)
    best_completion = None
    for marker in COMPLETION_MARKERS:
        marker_lower = marker.lower()
        idx = search_region_lower.find(marker_lower)
        if idx != -1:
            # Find sentence end after the completion marker
            marker_pos = search_start + idx
            rest = text[marker_pos:]
            sent_end = re.search(r"[.!?]\s+", rest)
            if sent_end:
                split_pos = marker_pos + sent_end.end()
                if best_completion is None or abs(split_pos - target_pos) < abs(
                    best_completion - target_pos
                ):
                    best_completion = split_pos

    if best_completion:
        return best_completion

    # Look for topic shift markers - split BEFORE these (new topic starting)
    best_shift = None
    for marker in TOPIC_SHIFT_MARKERS:
        marker_lower = marker.lower()
        idx = search_region_lower.find(marker_lower)
        if idx != -1:
            split_pos = search_start + idx
            if best_shift is None or abs(split_pos - target_pos) < abs(
                best_shift - target_pos
            ):
                best_shift = split_pos

    if best_shift:
        return best_shift

    # Fall back to sentence boundaries
    sentence_ends = []
    for match in re.finditer(r"[.!?]\s+", search_region):
        sentence_ends.append(search_start + match.end())

    if sentence_ends:
        # Return the one closest to target_pos
        return min(sentence_ends, key=lambda x: abs(x - target_pos))

    # Last resort: just use target_pos
    return target_pos


def split_into_chunks(
    text: str,
    target_words: int = TARGET_WORDS,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
) -> List[str]:
    """
    Split text into chunks of target_words, breaking at natural points.

    Returns:
        List of text chunks
    """
    text = clean_text(text)
    words = text.split()

    if len(words) <= max_words:
        return [text] if len(words) >= min_words else []

    chunks = []
    current_start = 0

    while current_start < len(text):
        # Estimate where we want to split (at target_words)
        remaining_words = len(text[current_start:].split())

        if remaining_words <= max_words:
            # Last chunk - take the rest
            chunk = text[current_start:].strip()
            if len(chunk.split()) >= min_words:
                chunks.append(chunk)
            break

        # Find approximate character position for target_words
        target_char_pos = current_start
        word_count = 0
        for i, char in enumerate(text[current_start:]):
            if char == " ":
                word_count += 1
                if word_count >= target_words:
                    target_char_pos = current_start + i
                    break

        # Find natural split point near target
        split_pos = find_natural_split_point(text, target_char_pos)

        chunk = text[current_start:split_pos].strip()
        if len(chunk.split()) >= min_words:
            chunks.append(chunk)

        current_start = split_pos

    return chunks


def get_openai_client():
    """Get OpenAI client if API key is available."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI

        return OpenAI(api_key=api_key)
    except ImportError:
        print("Warning: openai package not installed. Run: pip install openai")
        return None


def generate_initial_question(context: str, response: str, client) -> Optional[str]:
    """Generate the first question for a conversation based on context."""
    prompt = f"""Given this interviewer context and the beginning of Lant Pritchett's response, generate a natural question that would prompt this response.

The question should be specific and substantive. Output ONLY the question.

Interviewer said: {context[:1000]}

Lant's response begins: {response[:500]}

Question:"""

    try:
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150,
            temperature=0.4,
        )
        question = completion.choices[0].message.content.strip()
        question = re.sub(r'^["\'"]|["\'"]$', "", question)
        question = re.sub(r"^(Question:|Q:)\s*", "", question, flags=re.IGNORECASE)
        return question
    except Exception as e:
        print(f"    LLM error: {e}")
        return None


def generate_followup_question(
    previous_chunk: str, next_chunk: str, client
) -> Optional[str]:
    """
    Generate a natural follow-up question that bridges two chunks.
    References something from the previous chunk to create continuity.
    """
    prompt = f"""You are an interviewer talking to economist Lant Pritchett. He just said something, and you want to ask a follow-up question.

Generate a natural follow-up question that:
1. References or builds on something Lant just said
2. Would naturally lead to his next response
3. Sounds like a real interviewer (curious, engaged)

Previous response ended with: "{previous_chunk[-400:]}"

His next response will be about: "{next_chunk[:300]}"

Generate ONLY the follow-up question (1-2 sentences). Make it conversational, like "That's interesting - can you explain more about X?" or "You mentioned Y, how does that relate to Z?"

Follow-up question:"""

    try:
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=100,
            temperature=0.5,
        )
        question = completion.choices[0].message.content.strip()
        question = re.sub(r'^["\'"]|["\'"]$', "", question)
        return question
    except Exception as e:
        print(f"    LLM error: {e}")
        return None


def generate_lecture_question(chunk: str, chunk_index: int, client) -> Optional[str]:
    """Generate a question for a lecture chunk."""
    if chunk_index == 0:
        prompt = f"""This is the beginning of a lecture by economist Lant Pritchett. Generate an opening question that someone might ask to prompt this explanation.

Lecture begins: {chunk[:600]}

Generate ONLY the question:"""
    else:
        prompt = f"""This is part of a lecture by economist Lant Pritchett. Generate a follow-up question that would prompt this part of his explanation.

Lecture excerpt: {chunk[:600]}

Generate ONLY the question:"""

    try:
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=100,
            temperature=0.5,
        )
        question = completion.choices[0].message.content.strip()
        question = re.sub(r'^["\'"]|["\'"]$', "", question)
        question = re.sub(r"^(Question:|Q:)\s*", "", question, flags=re.IGNORECASE)
        return question
    except Exception as e:
        print(f"    LLM error: {e}")
        return None


def create_multi_turn_conversation(chunks: List[str], questions: List[str]) -> Dict:
    """
    Create a multi-turn conversation from chunks and questions.

    Returns:
        A single training example with multiple turns
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for question, chunk in zip(questions, chunks):
        messages.append({"role": "user", "content": question})
        messages.append({"role": "assistant", "content": chunk})

    return {"messages": messages}


def extract_qa_pairs(
    turns: List[Dict], min_response_words: int = MIN_RESPONSE_WORDS
) -> List[Tuple[str, str]]:
    """
    Extract Q&A pairs from conversation turns.

    Returns:
        List of (context, response) tuples
    """
    pairs = []

    for i, turn in enumerate(turns):
        if turn["role"] != "lant":
            continue

        response = clean_text(turn["text"])
        if len(response.split()) < min_response_words:
            continue

        # Gather preceding context (up to 3 turns back)
        context_parts = []
        for j in range(max(0, i - 3), i):
            if turns[j]["role"] == "other":
                context_parts.append(turns[j]["text"])

        context = clean_text(" ".join(context_parts))

        if context and response:
            pairs.append((context, response))

    return pairs


def process_interview(turns: List[Dict], llm_client) -> List[Dict]:
    """
    Process interview transcript into multi-turn training examples.
    Splits long responses and creates natural follow-up questions.
    """
    examples = []
    pairs = extract_qa_pairs(turns)

    for context, response in pairs:
        chunks = split_into_chunks(response)

        if not chunks:
            continue

        questions = []

        # Generate initial question from context
        if llm_client:
            first_q = generate_initial_question(context, chunks[0], llm_client)
            questions.append(first_q or context[:300])
        else:
            questions.append(context[:300])

        # Generate follow-up questions for subsequent chunks
        for i in range(1, len(chunks)):
            if llm_client:
                followup = generate_followup_question(
                    chunks[i - 1], chunks[i], llm_client
                )
                questions.append(followup or "Can you elaborate on that?")
            else:
                questions.append("Can you elaborate on that?")

        # Create multi-turn conversation
        # Group into conversations of 2-3 turns each
        turn_limit = TURNS_PER_EXAMPLE
        for start_idx in range(0, len(chunks), turn_limit):
            end_idx = min(start_idx + turn_limit, len(chunks))
            conv_chunks = chunks[start_idx:end_idx]
            conv_questions = questions[start_idx:end_idx]

            example = create_multi_turn_conversation(conv_chunks, conv_questions)
            examples.append(example)

    return examples


def process_lecture(turns: List[Dict], llm_client) -> List[Dict]:
    """
    Process lecture/monologue into multi-turn training examples.
    """
    examples = []

    full_text = " ".join(t["text"] for t in turns if t["role"] == "lant")
    chunks = split_into_chunks(full_text)

    if not chunks:
        return examples

    questions = []
    for i, chunk in enumerate(chunks):
        if llm_client:
            q = generate_lecture_question(chunk, i, llm_client)
            questions.append(q or "Can you explain your perspective on development?")
        else:
            questions.append("Can you explain your perspective on development?")

    # Group into conversations of 2-3 turns
    turn_limit = TURNS_PER_EXAMPLE
    for start_idx in range(0, len(chunks), turn_limit):
        end_idx = min(start_idx + turn_limit, len(chunks))
        conv_chunks = chunks[start_idx:end_idx]
        conv_questions = questions[start_idx:end_idx]

        example = create_multi_turn_conversation(conv_chunks, conv_questions)
        examples.append(example)

    return examples


def process_transcript(
    transcript: Dict, video_id: str, lant_speaker_id: Optional[str], llm_client=None
) -> List[Dict]:
    """Process one transcript into training examples."""
    if not lant_speaker_id:
        print(f"  Skipping: no lant_speaker_id in speaker_mapping.json")
        return []

    segments = transcript.get("segments", [])
    turns = merge_turns(segments, lant_speaker_id)

    if not turns:
        return []

    # Check if single-speaker (lecture) or multi-speaker (interview)
    has_other = any(t["role"] == "other" for t in turns)

    if has_other:
        examples = process_interview(turns, llm_client)
        print(f"  Interview: {len(examples)} multi-turn examples")
    else:
        examples = process_lecture(turns, llm_client)
        print(f"  Lecture: {len(examples)} multi-turn examples")

    return examples


def compute_stats(examples: List[Dict]) -> Dict:
    """Compute statistics about the training examples."""
    total_examples = len(examples)
    total_turns = 0
    total_assistant_words = 0
    response_lengths = []

    for ex in examples:
        for msg in ex["messages"]:
            if msg["role"] == "assistant":
                total_turns += 1
                words = len(msg["content"].split())
                total_assistant_words += words
                response_lengths.append(words)

    avg_words = total_assistant_words // total_turns if total_turns else 0
    avg_turns = total_turns / total_examples if total_examples else 0

    return {
        "total_examples": total_examples,
        "total_turns": total_turns,
        "total_words": total_assistant_words,
        "avg_words_per_response": avg_words,
        "avg_turns_per_example": round(avg_turns, 1),
        "min_response": min(response_lengths) if response_lengths else 0,
        "max_response": max(response_lengths) if response_lengths else 0,
    }


def main():
    """Main data preparation pipeline."""
    paths = get_paths()

    # Load environment variables
    if paths["env_file"].exists():
        load_dotenv(paths["env_file"])

    paths["output_dir"].mkdir(parents=True, exist_ok=True)

    # Load speaker mapping
    speaker_mapping = load_speaker_mapping(paths["speaker_mapping"])
    if not speaker_mapping:
        print("ERROR: Could not load speaker_mapping.json")
        print(
            "Please create data/speaker_mapping.json with lant_speaker_id for each video."
        )
        return

    # Try to get LLM client
    llm_client = get_openai_client()
    if llm_client:
        print("Using OpenAI to generate questions\n")
    else:
        print("No OPENAI_API_KEY found - using raw context as questions\n")

    transcript_files = sorted(paths["raw_dir"].glob("*_transcript.json"))
    print(f"Found {len(transcript_files)} transcripts\n")

    all_examples = []

    for tf in transcript_files:
        video_id = tf.stem.replace("_transcript", "")
        transcript = load_transcript(tf)
        title = transcript.get("metadata", {}).get("title", "Unknown")
        print(f"{video_id}: {title[:50]}...")

        # Get lant_speaker_id from speaker_mapping
        video_mapping = speaker_mapping.get(video_id, {})
        lant_speaker_id = video_mapping.get("lant_speaker_id")

        examples = process_transcript(transcript, video_id, lant_speaker_id, llm_client)

        # Add source metadata
        for ex in examples:
            ex["source"] = {"video_id": video_id, "title": title}

        all_examples.extend(examples)
        print(f"  -> {len(examples)} examples\n")

        # Rate limit if using LLM
        if llm_client and examples:
            time.sleep(0.3)

    # Write output
    output_path = paths["output_dir"] / "training_data.jsonl"
    with open(output_path, "w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Stats
    stats = compute_stats(all_examples)

    print("=" * 50)
    print("Training Data Statistics:")
    print("=" * 50)
    print(f"Total examples: {stats['total_examples']}")
    print(f"Total assistant turns: {stats['total_turns']}")
    print(f"Avg turns per example: {stats['avg_turns_per_example']}")
    print(f"Total words (Lant): {stats['total_words']:,}")
    print(f"Avg words per response: {stats['avg_words_per_response']}")
    print(f"Response range: {stats['min_response']}-{stats['max_response']} words")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
