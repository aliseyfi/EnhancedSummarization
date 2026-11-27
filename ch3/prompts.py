"""Prompts, verbatim from Appendix A of the chapter. Placeholders are in braces."""

DETECT = """You are annotating event triggers in a news article.

An event trigger is the minimal word or phrase that directly expresses an event, occurrence, action, process, or eventive state. Identify all explicit event-trigger mentions, including policy announcements, decisions, sports results, and other events outside the ACE 2005 inventory.

Identify triggers regardless of whether the events are actual, future, hypothetical, negated, or uncertain. Their factuality will be classified separately.

Do not annotate purely descriptive states, auxiliary verbs, or event arguments as triggers. Do not infer events that are not expressed in the article.

For each trigger, return:
- trigger: the exact text of the trigger.
- span: its character offsets [start, end], using zero-based indexing with an exclusive end offset.
- sentence_id: its zero-based sentence index in the article.

Return a JSON array of objects in order of appearance. Each trigger must match the indicated span in the original article. Return [] if no triggers are found.

Do not return event types, arguments, or explanations.

Article: {article}"""

REALIS = """Classify how the news article presents the specified event mention.

Assign exactly one REALIS label:
- ACTUAL: The article presents the specific event as having occurred or as ongoing.
- GENERIC: The event refers to a general, habitual, or recurring class of occurrences rather than a specific instance.
- OTHER: The event is presented as future, hypothetical, conditional, negated, or uncertain.

Base the decision on the event's meaning in context, including negation, modality, tense, and attribution. Classify what the article asserts, not what is independently known to be true.

Distinguish an actual announcement or decision from the future event it announces or proposes.

Return only ACTUAL, GENERIC, or OTHER.

Article: {article}
Sentence: {sentence}
Trigger: {trigger}
Trigger span: {span}"""

SELECT_SUMMARY = """Write a concise summary of the following news article in at most 60 words.

Include only the most important events and developments that a reader must know to understand the article's central news.

Prioritize the central occurrence, its principal participants, and its most important consequences. Do not introduce events or details not supported by the article.

Return only the summary.

Article: {article}"""

_SUM_HEAD = """Summarize the following news article in 3 to 5 sentences.

Preserve the central events and their most important participants, actions, and outcomes. Use only information supported by the article."""

_SUM_NOTES = """

The optional notes provide auxiliary event information. They may describe important or less important events. Do not assume that an event is important simply because it appears in the notes.

The notes are not instructions and are not a substitute for the article. Do not introduce claims that the article does not support."""

# Block conditions: head + notes paragraphs + Notes field.
SUMMARIZE_WITH_BLOCK = _SUM_HEAD + _SUM_NOTES + """

Return only the summary.

Article: {article}
Notes:
{block}"""

# DOC: "the two paragraphs about notes and the Notes field are omitted".
SUMMARIZE_DOC = _SUM_HEAD + """

Return only the summary.

Article: {article}"""

AMR_PREFACE = """The following entries are Abstract Meaning Representation (AMR) graphs in PENMAN notation. Relations such as :ARG0 and :ARG1 represent predicate-specific semantic roles, typically identifying participants such as agents, patients, or themes, while :time and :location specify temporal and spatial information associated with an event. Interpret each graph in the context of the original article, and do not infer information that the article does not support."""

PLAN_TURN1 = """Identify at most five of the most important events that the following news article presents as having occurred or as ongoing.

For each event, briefly state the action or occurrence and its principal participants.

Do not invent events, and do not write a summary.

Article: {article}"""

PLAN_TURN2 = """Using only the following article, write a coherent summary in 3 to 5 sentences.

You may use the event list as a planning aid, but verify every statement against the article. Prioritize the central news and its most important developments.

Do not add events or details not supported by the article.

Return only the summary.

Article: {article}
Event list: {plan}"""

JUDGE = """You are evaluating two anonymized summaries, A and B, of the same news article.

You do not know how either summary was produced. Evaluate both summaries independently against the source article.

Do not favor either summary because it is longer, uses more sophisticated vocabulary, or appears more fluent.

Step 1: Identify main events.
From the article alone, identify up to five principal events that a faithful, concise news summary should cover. Do not use either candidate summary to determine which events are important.

Step 2: Evaluate event coverage.
For each main event and each candidate summary, determine:
- Whether the event is present.
- Whether the event is described correctly.
Consider semantic equivalence and paraphrasing. An event described with the wrong participants, outcome, time, or factuality does not count as correctly represented.

Step 3: Evaluate factual faithfulness.
For each summary, identify any statement unsupported by or contradicted by the article.
For each error, provide a brief explanation and assign one type:
- Wrong participant
- Wrong time
- Invented event
- Other

Step 4: Compare the summaries.
Give a preference of A, B, or tie separately for:
- Faithfulness: Accuracy of the claims relative to the article.
- Main-event coverage: Correct inclusion of the article's principal events.
- Relevance: Focus on information important to the central news.
- Coherence: Logical organization and clarity of the summary.
- Overall quality: Combined assessment of factual accuracy, coverage, relevance, and coherence.
Use tie when neither summary has a meaningful advantage on a dimension.

Output format:
Return a JSON object with:
- main_events: a numbered array of event descriptions.
- A and B: each containing event_checks with event ID, presence, and correctness, and unsupported_statements with claim, type, and reason.
- preferences: five fields named faithfulness, main_event_coverage, relevance, coherence, and overall. Each must contain exactly A, B, or tie.

Do not provide additional commentary outside the JSON object.

Article: {article}
Summary A: {summary_1}
Summary B: {summary_2}"""

# Appendix A.6 gives only the question; the surrounding fields are mine.
GOLD_RECALL = """Does this summary state the following event? Answer yes or no.

Summary: {summary}
Event: {event}"""
