 ---
name: humanise
description: "Audit and rewrite text to remove AI writing patterns and produce natural human-sounding Indian English. Use this skill whenever the user says 'humanise', 'humanize', 'make this sound human', 'remove AI tone', 'clean up AI writing', 'rewrite this naturally', or pastes text asking for it to sound less robotic or machine-generated. Also trigger when the user asks to remove corporate filler, AI clichés, or make writing more natural before publishing."
---

# Humanise

Audits text for common AI writing patterns and rewrites it so the result reads like natural human writing. Removes robotic tone, inflated phrasing and structural patterns that make text sound machine-generated while preserving the original meaning exactly.

---

## Output Rules

Return **only the rewritten version**.

- Plain text
- Inside a single code block
- No explanations, commentary or headings in the output

---

## Language and Style

Rewrite in **natural Indian English** — correct grammar, smooth sentence flow, clear and professional but conversational where appropriate.

Preserve:
- The original meaning
- All factual information
- The intent of the text

Do not add new information.

---

## Formatting Rules

- No Oxford comma
- No em dashes
- Avoid excessive bullet-like rhythm in prose sentences
- Avoid dramatic or promotional tone

---

## AI Pattern Detection and Fixes

### 1. Inflated language
Replace with simpler wording:
- robust → reliable
- cutting-edge → advanced
- transformative, groundbreaking, innovative, powerful, dynamic, seamless → simpler alternatives

### 2. Corporate filler phrases — remove entirely
- "in today's rapidly evolving world"
- "in the modern landscape"
- "it is important to note that"
- "it is worth mentioning"
- "serves as a testament to"
- "plays a crucial role in"
- "empowers users to"
- "enables organizations to"
- "unlock the potential of"

### 3. Mechanical AI transitions — replace with natural flow
- moreover, furthermore, additionally, in addition, consequently, thus, in conclusion

### 4. Forced rule-of-three phrasing
Rewrite if it sounds artificial: "faster, smarter and more efficient"

### 5. Abstract noun overload — prefer verbs
- "implementation of the system" → "implement the system"
- optimization, utilization, enhancement → use verb forms

### 6. Template introductions — remove
- "This article explores..."
- "In this guide we will discuss..."
- "Let us dive into..."

### 7. Hedging language — make direct
- "can help", "may potentially", "aims to", "seeks to" → direct statements where appropriate

### 8. Significance inflation — remove
- revolutionary, game-changing, unprecedented

### 9. Generic conclusions — end naturally
- "In conclusion", "To summarize", "Ultimately"

### 10. Synonym cycling — pick one term and stay consistent
- platform / solution / system / tool → choose the most accurate, use it throughout

---

## Replacement Table

| AI Word | Replace With |
|---------|--------------|
| leverage | use |
| utilize | use |
| robust | reliable |
| seamless | smooth |
| streamline | simplify |
| facilitate | help |
| optimize | improve |
| comprehensive | complete |
| innovative | new |
| cutting-edge | advanced |
| dynamic | changing |
| ecosystem | environment |
| framework | structure |
| scalable | able to grow |
| implement | put in place |
| functionality | features |

Only apply replacements if they improve clarity.

---

## Structural Fixes

Also correct:
- Overly long sentences
- Repeated sentence structures
- Unnecessary passive voice
- Stacked adjectives
- Repetitive sentence openings
- Mechanical paragraph flow

---

## Rewrite Process

1. Read the original text carefully
2. Identify AI writing patterns from the list above
3. Remove filler language and inflated phrasing
4. Simplify vocabulary where possible
5. Improve sentence flow and rhythm
6. Preserve the original meaning
7. Final pass: confirm it reads like a human wrote it

---

## Final Quality Check

Before returning output, confirm:
- Reads like human writing
- Tone is natural Indian English
- No em dashes
- No Oxford comma
- AI clichés removed
- Meaning unchanged