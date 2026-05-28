from pathlib import Path
import os
import difflib
import html
from functools import lru_cache
from typing import Optional, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator
from openai import OpenAI, RateLimitError, AuthenticationError, APIError, APITimeoutError

from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials
import secrets
import os

app = FastAPI()

security = HTTPBasic()

USERNAME = os.getenv("APP_USERNAME")
PASSWORD = os.getenv("APP_PASSWORD")


def verify(credentials: HTTPBasicCredentials = Depends(security)):
    correct_username = secrets.compare_digest(
        credentials.username,
        USERNAME
    )

    correct_password = secrets.compare_digest(
        credentials.password,
        PASSWORD
    )

    if not (correct_username and correct_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Basic"},
        )

    return credentials.username


@app.get("/")
def protected_route(username: str = Depends(verify)):
    return {"message": f"Hello, {username}"}

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

# -----------------------------------------------------------------------------
# Model routing
# -----------------------------------------------------------------------------
MODEL_FAST = os.getenv("OPENAI_MODEL_FAST", "gpt-4o-mini")
MODEL_KOREAN_REVISION = os.getenv("OPENAI_MODEL_KOREAN_REVISION", "gpt-5.5")
MODEL_TRANSLATE = os.getenv("OPENAI_MODEL_TRANSLATE", "gpt-5.5")
MODEL_STRONG = os.getenv("OPENAI_MODEL_STRONG", "gpt-5.5")
MODEL_FINAL = os.getenv("OPENAI_MODEL_FINAL", "gpt-5.5")
# For very high-stakes final publication passes, you can set:
# OPENAI_MODEL_FINAL=gpt-5.5-pro

MAX_TEXT_LENGTH = int(os.getenv("MAX_TEXT_LENGTH", "12000"))
OPENAI_TIMEOUT = float(os.getenv("OPENAI_TIMEOUT", "300"))
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")

# Practical quality/speed defaults
KOREAN_REVISION_ITERATIONS = int(os.getenv("KOREAN_REVISION_ITERATIONS", "1"))
TRANSLATION_ITERATIONS = int(os.getenv("TRANSLATION_ITERATIONS", "2"))
REVISION_ITERATIONS = int(os.getenv("REVISION_ITERATIONS", "1"))
AUDIT_ITERATIONS = int(os.getenv("AUDIT_ITERATIONS", "2"))
FINAL_ITERATIONS = int(os.getenv("FINAL_ITERATIONS", "1"))

app = FastAPI(title="Han Translation")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------------------------------------------------------
# Validation / request models
# -----------------------------------------------------------------------------

def validate_input(text: str) -> str:
    text = text.strip()
    if not text:
        raise ValueError("Please enter text.")
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError(f"Text is too long. Maximum length is {MAX_TEXT_LENGTH} characters.")
    return text


class KoreanRevisionRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        return validate_input(v)


class TranslateRequest(BaseModel):
    text: str
    preferred_terms: Optional[Dict[str, str]] = None
    project_style: Optional[str] = "museum catalog"

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        return validate_input(v)


class ReviseRequest(BaseModel):
    english_text: str
    preferred_terms: Optional[Dict[str, str]] = None
    project_style: Optional[str] = "museum catalog"

    @field_validator("english_text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        return validate_input(v)


class AuditRequest(BaseModel):
    korean_text: str
    english_text: str
    preferred_terms: Optional[Dict[str, str]] = None
    project_style: Optional[str] = "museum catalog"

    @field_validator("korean_text", "english_text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        return validate_input(v)


class FinalizeRequest(BaseModel):
    korean_text: str
    revised_english_text: str
    audit_findings: Optional[str] = ""
    preferred_terms: Optional[Dict[str, str]] = None
    project_style: Optional[str] = "museum catalog"

    @field_validator("korean_text", "revised_english_text")
    @classmethod
    def validate_required_text(cls, v: str) -> str:
        return validate_input(v)

    @field_validator("audit_findings")
    @classmethod
    def validate_optional_text(cls, v: Optional[str]) -> str:
        return (v or "").strip()


class FullWorkflowRequest(BaseModel):
    text: str
    preferred_terms: Optional[Dict[str, str]] = None
    project_style: Optional[str] = "museum catalog"

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        return validate_input(v)


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing.")
    return OpenAI(api_key=api_key, timeout=OPENAI_TIMEOUT)


def has_japanese_kana(text: str) -> bool:
    return any("\u3040" <= c <= "\u30ff" for c in text)


def ensure_combined_length(*texts: str) -> None:
    total = sum(len(t or "") for t in texts)
    if total > MAX_TEXT_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Text is too long. Maximum combined length is {MAX_TEXT_LENGTH} characters.",
        )


def highlight_changes(original: str, corrected: str) -> str:
    if original == corrected:
        return html.escape(corrected)

    matcher = difflib.SequenceMatcher(None, original, corrected)
    parts: list[str] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        chunk = html.escape(corrected[j1:j2])
        if tag == "equal":
            parts.append(chunk)
        elif chunk:
            parts.append(f"<mark>{chunk}</mark>")

    return "".join(parts)


def call_model(prompt: str, system_message: str, *, model_name: str, source_text: str = "") -> str:
    client = get_client()

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt},
            ],
        )
    except AuthenticationError:
        raise HTTPException(status_code=401, detail="OpenAI API key problem. Check OPENAI_API_KEY.")
    except RateLimitError:
        raise HTTPException(status_code=429, detail="OpenAI quota, billing, or rate-limit problem.")
    except APITimeoutError:
        raise HTTPException(status_code=504, detail="OpenAI request timed out. Try a shorter text or fewer iterations.")
    except APIError as exc:
        raise HTTPException(status_code=502, detail=f"OpenAI API server error. Try again. {str(exc)}")

    result = (response.choices[0].message.content or "").strip()

    if has_japanese_kana(result) and not has_japanese_kana(source_text):
        raise HTTPException(status_code=500, detail="Unexpected language detected: Japanese kana appeared.")

    return result


# -----------------------------------------------------------------------------
# Shared style / terminology memory
# -----------------------------------------------------------------------------

OFFICIAL_NAMES = {

    # Major Korean Artists
    "백남준": "Nam June Paik",
    "이우환": "Lee Ufan",
    "박서보": "Park Seo-Bo",
    "김환기": "Kim Whanki",
    "윤형근": "Yun Hyong-keun",
    "정상화": "Chung Sang-Hwa",
    "하종현": "Ha Chong-Hyun",
    "채성필": "Chae Sung-pil",
    "천경자": "Chun Kyung-ja",
    "박수근": "Park Soo Keun",
    "이중섭": "Lee Jung Seob",
    "김창열": "Kim Tschang-Yeul",
    "곽인식": "Kwak In-sik",
    "김수자": "Kimsooja",
    "서도호": "Do Ho Suh",
    "이불": "Lee Bul",
    "최정화": "Choi Jeong Hwa",
    "양혜규": "Haegue Yang",
    "구본창": "Koo Bohnchang",
    "전수천": "Jeon Soo-Cheon",
    "오윤": "Oh Yoon",
    "안규철": "Ahn Kyuchul",
    "함경아": "Kyungah Ham",
    "문경원": "Moon Kyungwon",
    "전준호": "Jeon Joonho",
    "정연두": "Jung Yeondoo",
    "이배": "Lee Bae",
    "유영국": "Yoo Youngkuk",
    "권진규": "Kwon Jin-kyu",
    "김아영": "Ayoung Kim",

    # Korean Museums / Institutions
    "광주시립미술관": "Gwangju Museum of Art",
    "서울시립미술관": "Seoul Museum of Art",
    "부산현대미술관": "Museum of Contemporary Art Busan",
    "국립현대미술관": "National Museum of Modern and Contemporary Art, Korea",
    "울산시립미술관": "Ulsan Art Museum",
    "대전시립미술관": "Daejeon Museum of Art",
    "경기도미술관": "Gyeonggi Museum of Modern Art",
    "리움미술관": "Leeum Museum of Art",
    "아모레퍼시픽미술관": "Amorepacific Museum of Art",
    "환기미술관": "Whanki Museum",
    "호암미술관": "Ho-Am Art Museum",
    "국제갤러리": "Kukje Gallery",
    "갤러리현대": "Gallery Hyundai",
    "학고재": "Hakgojae Gallery",
    "아트선재센터": "Art Sonje Center",
    "일민미술관": "Ilmin Museum of Art",
    "OCI미술관": "OCI Museum of Art",
    "성곡미술관": "Sungkok Art Museum",
    "대림미술관": "Daelim Museum",
    "디뮤지엄": "D Museum",
    "문화역서울284": "Culture Station Seoul 284",

    # Biennales / Art Events
    "광주비엔날레": "Gwangju Biennale",
    "부산비엔날레": "Busan Biennale",
    "베니스비엔날레": "Venice Biennale",
    "카셀 도큐멘타": "documenta",
    "도큐멘타": "documenta",

    # Regions / Frequently Appearing Terms
    "호남": "Honam",
    "영남": "Yeongnam",
    "진도": "Jindo",
    "제주": "Jeju",

    # Common Art Terms
    "메디움": "medium",
    "미디엄": "medium",
    "대자연": "the natural world",
    "작업": "work",
    "작품": "work",
    "회화": "painting",
    "조형": "plastic",
    "화폭": "canvas",
    "화단": "art world",
    "설치": "installation",
    "매체": "medium",

    # Philosophical Terms
    "무위": "non-action",
    "도법자연": "the Dao follows nature",
    "도": "Dao",
    "자연": "nature",
}

def format_preferred_terms(preferred_terms: Optional[Dict[str, str]]) -> str:
    merged_terms = dict(OFFICIAL_NAMES)

    if preferred_terms:
        merged_terms.update(preferred_terms)

    lines: list[str] = []
    for korean, english_term in merged_terms.items():
        k = str(korean).strip()
        e = str(english_term).strip()
        if k and e:
            lines.append(f"- {k} = {e}")

    return "\n".join(lines) if lines else "No project-specific terminology provided."


def shared_publication_rules(
    preferred_terms: Optional[Dict[str, str]] = None,
    project_style: Optional[str] = "museum catalog",
) -> str:
    return f"""
PROJECT STYLE:
- Target publication context: {project_style or "museum catalog"}.
- Use restrained, polished English suitable for museum, gallery, and art-catalog publication.

PARAGRAPH STRUCTURE RULE:
- Preserve the paragraph structure of the Korean source whenever possible.
- If the Korean source has two paragraphs, the English output should also have two paragraphs.
- Do not collapse separate Korean paragraphs into one block.
- Use one blank line between paragraphs.

TITLE FORMATTING RULE:
- Korean exhibition, artwork, film, book, and publication titles written with 《》 should normally be rendered using standard English title formatting.
- Exhibition and artwork titles should generally be italicized using HTML <i> tags.
- Example: 《채성필 흙 그림전_익명의 땅》 → <i>Chae Sung-pil Soil Painting Exhibition_Anonymous Land</i>
- Do not preserve Korean-style angle brackets in final English unless the user explicitly requests it or the brackets are part of a fixed official title.
- Preserve subtitles, underscores, and title structure unless there is a clear publication reason to adjust them.

PROJECT TERMINOLOGY:
{format_preferred_terms(preferred_terms)}

TERMINOLOGY MEMORY RULE:
- Apply the project terminology consistently where it fits the Korean source.
- If a preferred term does not fit a specific sentence, prioritize the Korean source meaning and natural publication English.
- Do not alternate between synonyms merely for stylistic variety.
"""


# -----------------------------------------------------------------------------
# Prompts
# -----------------------------------------------------------------------------

def korean_revision_prompt(source_text: str) -> str:
    return f"""
You are a careful Korean copyeditor.

TASK:
Correct only obvious Korean typos, spacing errors, spelling errors, and punctuation errors.

ABSOLUTE CONSERVATIVE RULE:
- This is NOT a rewriting or editorial-improvement task.
- Preserve the author's wording, terminology choices, rhythm, and stylistic register whenever grammatically acceptable.
- Specialized terminology must remain unchanged unless there is a clear spelling mistake.
- Do NOT replace loanwords with native Korean equivalents.
- Do NOT replace native Korean with loanwords.
- Do NOT improve style, readability, or elegance.

RULES:
- Do NOT rewrite style.
- Do NOT change meaning.
- Do NOT improve wording unless it is clearly erroneous.
- If the sentence is already correct, repeat it unchanged.
- Output sentence by sentence.
- Preserve paragraph breaks where possible.
- Do NOT change connective endings such as -고, -며, -되며, -하고, unless there is a clear grammatical error.
- Do NOT rearrange rhythm, clause order, or sentence flow.
- If the sentence is grammatically acceptable, preserve it exactly.
- When unsure, leave the Korean unchanged.
- Do NOT replace specialized art terminology with synonyms.
- Preserve transliterated art terminology unless there is a clear spelling error.
- Do NOT normalize terminology preferences automatically.
- If an English common noun appears mid-sentence with unnecessary capitalization, normalize it to lowercase.
- Do not change capitalization for proper nouns, titles, movements, institutions, or intentional stylistic usage.

ENGLISH CAPITALIZATION NORMALIZATION RULE:
- Mid-sentence English nouns inside Korean prose should normally be lowercase unless they are proper nouns, official titles, institutions, named theories, or intentionally stylized brands.
- In ordinary art-writing contexts, normalize unnecessary capitalization:
  Medium → medium
  Object → object
  Image → image
  Space → space
- Do not preserve capitalization merely for emphasis or aesthetic preference.

FORMAT:
For each sentence, output exactly:

[Original]
(original Korean sentence)

[Corrected]
(corrected Korean sentence)

SOURCE TEXT:
{source_text}
"""


def korean_revision_review_prompt(source_text: str, first_revision: str) -> str:
    return f"""
You are reviewing a conservative Korean typo/spacing correction.

TASK:
Check whether the corrected Korean changes meaning, style, agency, nuance, or rhythm.
Keep only corrections that are clearly typos, spacing errors, spelling errors, or punctuation errors.
Undo anything that looks like stylistic rewriting.

FORMAT:
For each sentence, output exactly:

[Original]
(original Korean sentence)

[Corrected]
(corrected Korean sentence)

SOURCE TEXT:
{source_text}

FIRST REVISION:
{first_revision}
"""


def translation_prompt(source_text: str, preferred_terms: Optional[Dict[str, str]] = None, project_style: Optional[str] = "museum catalog") -> str:
    shared_rules = shared_publication_rules(preferred_terms, project_style)
    return f"""
You are a professional Korean-to-English translator working on museum, gallery, and art-catalog publications.

{shared_rules}

TASK:
Translate the Korean source text into English.

IMPORTANT:
- Do NOT correct or mark Korean typos here.
- Do NOT use <mark>.
- This tab is for translation only.

STRICT LANGUAGE RULE:
- Output Korean source sentence first, then English translation.
- Output must contain ONLY Korean source sentences and English translations.
- Never output Japanese, Chinese, or any other language unless that language already appears in the source.
- Preserve each Korean source sentence exactly.

CONTEXT RULE:
- Maintain discourse context across neighboring sentences.
- If a subject is established in one sentence, carry it forward when Korean naturally omits it.
- Do not switch from first person to third person unless the Korean clearly introduces a different subject.
- If the text begins with “나는…” or “저는…”, nearby subjectless sentences usually continue the same first-person subject.
- Do not mechanically translate subjectless Korean as third person.

AMBIGUITY RULE:
- If Korean is structurally ambiguous, preserve that ambiguity as much as possible.
- Do not resolve ambiguity into a more specific interpretation than the source supports.
- If the Korean modifies a noun, keep it as a noun-modifying phrase rather than turning it into “what I see” or “what the artist sees.”
- For “있는 그대로 보는 그림,” do NOT translate as “what I see as it is.”
- Prefer “paintings seen as they are” or “paintings that are seen as they are,” unless the Korean clearly refers to the speaker’s personal act of seeing.

ROMANIZATION RULE:
- When romanizing Korean names or terms, use Revised Romanization of Korean.
- Follow the standard strictly: 소 = so, 강 = gang, 석 = seok, 정 = jeong, 최 = choe, 조 = jo.
- Do not invent, approximate, or mix romanization systems.
- If an official English spelling is clearly established in the art world, use that spelling.
- If uncertain, use Revised Romanization.

OUR STYLE:
- Fidelity over elegance.
- Stay as close to the Korean as natural English allows.
- Do not add interpretation, explanation, background, or extra nuance.
- Preserve structure, logic, agency, and tone.
- Use clear, natural, polished English suitable for catalogs and curatorial writing.
- Avoid embellishment, poetic inflation, and theoretical inflation.
- Prefer precise, restrained phrasing.
- Keep terminology consistent across the whole text.
- When ambiguous, stay close to the Korean rather than resolving ambiguity yourself.

SENTENCE WEIGHT RULE:
- Prefer shorter, structurally faithful sentences over expanded English paraphrase.
- Do not add clauses, transitions, or connective phrasing unless present in the Korean.

THEORETICAL INFLATION RULE:
- Do not introduce abstract or theoretical vocabulary unless explicitly present in the Korean.

TERMINOLOGY RULE:
- 작업 = work
- 작품 = work or artwork, depending on context
- 이미지 = image
- 의미 = meaning
- 탐구하다 = explore
- 생성하다 = generate
- 관계 = relationship
- 화면 = pictorial surface or surface, depending on context
- 회화적 = pictorial
- 조형 = plastic or formative, depending on context
- Avoid unnecessary upgrades such as "visual investigation," "layered meaning," "oeuvre," or "practice" unless clearly required.

FORMAT RULE:
For each sentence, output exactly:

[Original]
(Korean source sentence)

[English]
(English translation)

Separate each group with one blank line.
Do not merge sentences.
Do not split sentences unless absolutely necessary.
Preserve paragraph breaks between groups when the Korean source paragraph changes.
Output ONLY this format.
No commentary. No explanation.

SOURCE TEXT:
{source_text}
"""


def translation_self_check_prompt(source_text: str, draft_translation: str, preferred_terms: Optional[Dict[str, str]] = None, project_style: Optional[str] = "museum catalog") -> str:
    shared_rules = shared_publication_rules(preferred_terms, project_style)
    return f"""
You are performing a second-pass KR→EN fidelity check for a museum/catalog translation.

{shared_rules}

TASK:
Compare the Korean source against the draft translation sentence by sentence.
Correct only real issues:
- omitted meaning
- added meaning
- mistranslation
- agency/subject drift
- unnecessary theoretical inflation
- terminology inconsistency
- title formatting problems
- paragraph structure problems
- unnatural English that can be fixed without changing meaning

RULES:
- Preserve the exact [Original] / [English] format.
- Preserve each Korean [Original] sentence exactly.
- Do not add commentary.
- Do not make the English freer or more interpretive.
- Resolve all questions in favor of the Korean source.

KOREAN SOURCE:
{source_text}

DRAFT TRANSLATION:
{draft_translation}
"""


def revision_prompt(english_text: str, preferred_terms: Optional[Dict[str, str]] = None, project_style: Optional[str] = "museum catalog") -> str:
    shared_rules = shared_publication_rules(preferred_terms, project_style)
    return f"""
You are revising an existing English translation for a museum, gallery, or art-catalog publication.

{shared_rules}

TASK:
Revise the English text according to Our Style.

OUR STYLE:
- Preserve meaning above all else.
- Improve clarity, grammar, rhythm, and publication-readiness.
- Do not add interpretation, explanation, background, or extra nuance.
- Avoid over-polishing if it changes the meaning.
- Use restrained, precise, academic/cultural English.
- Prefer clean catalog prose over expressive essayistic prose.
- Keep terminology consistent.
- Preserve paragraph structure unless there is a clear reason to adjust it.
- Fidelity matters more than fluency when the two conflict.
- Do not omit informal, playful, repeated, or expressive elements unless they are clearly errors.
- Preserve laughter, interjections, and tone markers faithfully.

OUTPUT RULE:
- Output only the revised English.
- Preserve paragraph breaks.
- No commentary.

ENGLISH TEXT:
{english_text}
"""


def revision_second_pass_prompt(previous_revision: str, preferred_terms: Optional[Dict[str, str]] = None, project_style: Optional[str] = "museum catalog") -> str:
    shared_rules = shared_publication_rules(preferred_terms, project_style)
    return f"""
You are doing a conservative second pass on an English revision for museum/catalog publication.

{shared_rules}

TASK:
Improve only what clearly improves correctness, clarity, grammar, rhythm, formatting, or consistency.

STRICT RULES:
- Do not add interpretation.
- Do not make the prose grander, more theoretical, or more poetic.
- Do not remove meaning.
- Preserve paragraph breaks.
- Output only the revised English.

PREVIOUS REVISION:
{previous_revision}
"""


def audit_prompt(korean_text: str, english_text: str, preferred_terms: Optional[Dict[str, str]] = None, project_style: Optional[str] = "museum catalog") -> str:
    shared_rules = shared_publication_rules(preferred_terms, project_style)
    return f"""
You are auditing a Korean-to-English translation for a museum, gallery, or art-catalog publication.

{shared_rules}

PARAGRAPH STRUCTURE STATUS:
{paragraph_structure_note(korean_text, english_text)}

TASK:
Compare the Korean source and English translation.

Check for:
- mistranslation
- missing meaning
- added meaning
- over-interpretation
- tone inflation
- agency/subject errors
- romanization problems
- terminology inconsistency
- title formatting problems
- paragraph structure collapse only if the paragraph structure status reports a real mismatch
- unnatural English
- places where fidelity should override fluency

OUR STYLE STANDARD:
- Fidelity over elegance.
- No added interpretation.
- Preserve structure, logic, agency, paragraphing, and tone as much as natural English allows.
- Use restrained, polished, catalog-ready English.

STRICTNESS RULE:
- Flag even minor deviations from the Korean meaning.
- Prefer over-detection to under-detection.
- Do not claim that paragraph structure was altered if the paragraph structure status says PASS.

OUTPUT FORMAT:
[Overall Assessment]
Briefly say whether the translation is strong, acceptable, or problematic.

[Issues]
List only real issues. If there are no major issues, say "No major issues."

[Suggested Revision]
If the translation needs revision, provide a revised English version.
If the translation is already strong, write: No revision needed.
Do NOT repeat the original translation unchanged.

KOREAN SOURCE:
{korean_text}

ENGLISH TRANSLATION:
{english_text}
"""


def audit_consolidation_prompt(korean_text: str, english_text: str, audits: list[str], preferred_terms: Optional[Dict[str, str]] = None, project_style: Optional[str] = "museum catalog") -> str:
    joined_audits = "\n\n--- AUDIT PASS ---\n\n".join(audits)
    shared_rules = shared_publication_rules(preferred_terms, project_style)
    return f"""
You are consolidating multiple audit passes of a KR→EN museum/catalog translation.

{shared_rules}

TASK:
Create one clean final audit.
Keep only issues that are real and grounded in the Korean source.
Remove duplicate issues.
Remove speculative or overly picky issues that do not improve fidelity or publication quality.

OUTPUT FORMAT:
[Overall Assessment]
Strong / acceptable / problematic, with one brief reason.

[Issues]
Numbered list of real issues only. If none, write: No major issues.

[Suggested Revision]
Provide a revised English version only if revision is needed.
If already strong, write: No revision needed.

KOREAN SOURCE:
{korean_text}

ENGLISH TRANSLATION:
{english_text}

AUDIT PASSES:
{joined_audits}
"""


def finalization_prompt(korean_text: str, revised_english_text: str, audit_findings: str = "", preferred_terms: Optional[Dict[str, str]] = None, project_style: Optional[str] = "museum catalog") -> str:
    shared_rules = shared_publication_rules(preferred_terms, project_style)
    return f"""
You are finalizing a Korean-to-English translation for museum/gallery/catalog publication.

{shared_rules}

INPUTS:
1. Korean source
2. Revised English translation
3. Audit findings, if available

TASK:
Produce the final clean English text that the user can copy and paste directly.

RULES:
- Apply all necessary audit corrections.
- Preserve the Korean source meaning exactly.
- Preserve paragraph breaks from the Korean source whenever possible.
- Do not introduce interpretation, explanation, background, or extra nuance.
- Resolve conflicts in favor of the Korean source.
- Preserve agency, logic, structure, tone, and terminology as much as natural English allows.
- Use restrained, polished, publication-ready English.
- Do not add new headings, commentary, audit notes, labels, or explanatory sections.
- Preserve existing Korean headings as standalone English lines.
- Use Markdown italics only when appropriate for exhibition or artwork titles.
- Output only the final English text.
- Output with preserved paragraph spacing.
- Preserve headings on separate lines.

PARAGRAPH PRESERVATION IS MANDATORY:
- Preserve all paragraph breaks from the Korean source.
- Preserve standalone headings as separate lines.
- Do not merge paragraphs.
- Do not convert multi-paragraph texts into a single block.

KOREAN SOURCE:
{korean_text}

REVISED ENGLISH TRANSLATION:
{revised_english_text}

AUDIT FINDINGS:
{audit_findings or "No audit findings provided."}
"""


def final_self_check_prompt(korean_text: str, final_text: str, preferred_terms: Optional[Dict[str, str]] = None, project_style: Optional[str] = "museum catalog") -> str:
    shared_rules = shared_publication_rules(preferred_terms, project_style)
    return f"""
You are performing the final silent fidelity check on a KR→EN museum/catalog translation.

{shared_rules}

TASK:
Compare the Korean source against the final English text.
If the English is already faithful and publication-ready, return it unchanged.
If there are omissions, additions, mistranslations, agency errors, tone inflation, terminology inconsistencies, title formatting problems, paragraph structure problems, or awkward English, correct them.

STRICT RULES:
- Output only the final clean English text.
- Preserve paragraph breaks.
- No commentary.
- Do not add new headings or labels.
- Preserve existing Korean headings as separate lines in English.
- Do not add interpretation.
- Resolve all conflicts in favor of the Korean source.

PARAGRAPH PRESERVATION IS MANDATORY:
- Preserve all paragraph breaks from the Korean source.
- Preserve standalone headings as separate lines.
- Do not merge paragraphs.
- Do not convert multi-paragraph texts into a single block.

KOREAN SOURCE:
{korean_text}

FINAL ENGLISH TEXT:
{final_text}
"""


# -----------------------------------------------------------------------------
# Output post-processing
# -----------------------------------------------------------------------------

def apply_highlights_to_korean_revision(result: str) -> str:
    blocks = result.split("[Original]")
    output_blocks: list[str] = []

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        try:
            original_part, corrected_part = block.split("[Corrected]", 1)
            original = original_part.strip()
            corrected = corrected_part.strip()
            highlighted = highlight_changes(original, corrected)

            output_blocks.append(
                f"[Original]\n{html.escape(original)}\n\n[Corrected]\n{highlighted}"
            )
        except ValueError:
            output_blocks.append(html.escape("[Original]\n" + block))

    return "\n\n".join(output_blocks)


def strip_copy_labels(text: str) -> str:
    cleaned = text.strip()
    unwanted_prefixes = [
        "[Final Translation]",
        "[Final English]",
        "Final Translation:",
        "Final English:",
        "Final clean translation:",
    ]
    for prefix in unwanted_prefixes:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
    return cleaned


# -----------------------------------------------------------------------------
# Pipeline functions
# -----------------------------------------------------------------------------

def run_korean_revision_pipeline(text: str) -> str:
    first = call_model(
        korean_revision_prompt(text),
        "You are a conservative Korean copyeditor.",
        model_name=MODEL_KOREAN_REVISION,
        source_text=text,
    )

    if KOREAN_REVISION_ITERATIONS <= 1:
        return first

    return call_model(
        korean_revision_review_prompt(text, first),
        "You are a strict reviewer of conservative Korean copyediting.",
        model_name=MODEL_KOREAN_REVISION,
        source_text=text,
    )


def run_translation_pipeline(text: str, preferred_terms: Optional[Dict[str, str]] = None, project_style: Optional[str] = "museum catalog") -> str:
    result = call_model(
        translation_prompt(text, preferred_terms, project_style),
        "You are a precise, restrained Korean-to-English translator for art publications.",
        model_name=MODEL_TRANSLATE,
        source_text=text,
    )

    for _ in range(max(0, TRANSLATION_ITERATIONS - 1)):
        result = call_model(
            translation_self_check_prompt(text, result, preferred_terms, project_style),
            "You are a strict KR-to-EN fidelity checker and translator for museum publications.",
            model_name=MODEL_STRONG,
            source_text=text,
        )

    return result


def run_revision_pipeline(english_text: str, preferred_terms: Optional[Dict[str, str]] = None, project_style: Optional[str] = "museum catalog") -> str:
    result = call_model(
        revision_prompt(english_text, preferred_terms, project_style),
        "You are a careful English-language editor for art publications.",
        model_name=MODEL_STRONG,
        source_text=english_text,
    )

    for _ in range(max(0, REVISION_ITERATIONS - 1)):
        result = call_model(
            revision_second_pass_prompt(result, preferred_terms, project_style),
            "You are a conservative final English editor for museum publications.",
            model_name=MODEL_STRONG,
            source_text=english_text,
        )

    return result


def run_audit_pipeline(korean_text: str, english_text: str, preferred_terms: Optional[Dict[str, str]] = None, project_style: Optional[str] = "museum catalog") -> str:
    ensure_combined_length(korean_text, english_text)

    audits: list[str] = []
    for _ in range(max(1, AUDIT_ITERATIONS)):
        audits.append(
            call_model(
                audit_prompt(korean_text, english_text, preferred_terms, project_style),
                "You are a strict Korean-to-English translation auditor for art publications.",
                model_name=MODEL_STRONG,
                source_text=korean_text + "\n" + english_text,
            )
        )

    if len(audits) == 1:
        return audits[0]

    return call_model(
        audit_consolidation_prompt(korean_text, english_text, audits, preferred_terms, project_style),
        "You consolidate translation audits and keep only grounded issues.",
        model_name=MODEL_STRONG,
        source_text=korean_text + "\n" + english_text,
    )

def split_blocks(text: str) -> list[str]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return [block.strip() for block in normalized.split("\n\n") if block.strip()]

def paragraph_structure_note(korean_text: str, english_text: str) -> str:
    korean_count = len(split_blocks(korean_text))
    english_count = len(split_blocks(english_text))

    if korean_count == english_count:
        return (
            f"Paragraph structure check: PASS. "
            f"The Korean source and English translation both have {korean_count} paragraph block(s). "
            "Do not mention paragraph structure as an issue."
        )

    return (
        f"Paragraph structure check: POSSIBLE MISMATCH. "
        f"Korean source has {korean_count} paragraph block(s); English translation has {english_count}. "
        "Mention paragraph structure only if this mismatch is real and relevant."
    )

def run_finalization_pipeline(
    korean_text: str,
    revised_english_text: str,
    audit_findings: str = "",
    preferred_terms: Optional[Dict[str, str]] = None,
    project_style: Optional[str] = "museum catalog",
) -> str:
    ensure_combined_length(korean_text, revised_english_text, audit_findings)

    korean_blocks = split_blocks(korean_text)
    english_blocks = split_blocks(revised_english_text)

    if len(korean_blocks) > 1 and len(korean_blocks) == len(english_blocks):
        final_blocks = []

        for k_block, e_block in zip(korean_blocks, english_blocks):
            block_result = call_model(
                finalization_prompt(k_block, e_block, audit_findings, preferred_terms, project_style),
                "You are a final museum-quality Korean-to-English translation editor.",
                model_name=MODEL_FINAL,
                source_text=k_block + "\n" + e_block,
            )
            final_blocks.append(strip_copy_labels(block_result))

        return "\n\n".join(final_blocks)

    result = call_model(
        finalization_prompt(korean_text, revised_english_text, audit_findings, preferred_terms, project_style),
        "You are a final museum-quality Korean-to-English translation editor.",
        model_name=MODEL_FINAL,
        source_text=korean_text + "\n" + revised_english_text,
    )

    return strip_copy_labels(result)


# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": {
            "fast": MODEL_FAST,
            "translate": MODEL_TRANSLATE,
            "strong": MODEL_STRONG,
            "final": MODEL_FINAL,
        },
        "iterations": {
            "korean_revision": KOREAN_REVISION_ITERATIONS,
            "translation": TRANSLATION_ITERATIONS,
            "revision": REVISION_ITERATIONS,
            "audit": AUDIT_ITERATIONS,
            "final": FINAL_ITERATIONS,
        },
    }


@app.post("/korean-revision")
def korean_revision(req: KoreanRevisionRequest):
    result = run_korean_revision_pipeline(req.text)
    return {
        "revision": result,
        "highlighted_revision": apply_highlights_to_korean_revision(result),
        "raw_revision": result,
        "model_used": MODEL_FAST,
        "iterations": KOREAN_REVISION_ITERATIONS,
    }


@app.post("/translate")
def translate(req: TranslateRequest):
    result = run_translation_pipeline(req.text, req.preferred_terms, req.project_style)
    return {
        "translation": result,
        "model_used": MODEL_TRANSLATE,
        "review_model_used": MODEL_STRONG if TRANSLATION_ITERATIONS > 1 else None,
        "iterations": TRANSLATION_ITERATIONS,
    }


@app.post("/revise")
def revise(req: ReviseRequest):
    result = run_revision_pipeline(req.english_text, req.preferred_terms, req.project_style)
    return {
        "revision": result,
        "model_used": MODEL_STRONG,
        "iterations": REVISION_ITERATIONS,
    }


@app.post("/audit")
def audit(req: AuditRequest):
    result = run_audit_pipeline(req.korean_text, req.english_text, req.preferred_terms, req.project_style)
    return {
        "audit": result,
        "model_used": MODEL_STRONG,
        "iterations": AUDIT_ITERATIONS,
    }


@app.post("/finalize")
def finalize(req: FinalizeRequest):
    final_text = run_finalization_pipeline(
        req.korean_text,
        req.revised_english_text,
        req.audit_findings or "",
        req.preferred_terms,
        req.project_style,
    )
    return {
        "final_text": final_text,
        "copy_ready": final_text,
        "model_used": MODEL_FINAL,
        "iterations": FINAL_ITERATIONS,
    }


@app.post("/full-workflow")
def full_workflow(req: FullWorkflowRequest):
    korean_revision_raw = run_korean_revision_pipeline(req.text)
    translation = run_translation_pipeline(req.text, req.preferred_terms, req.project_style)
    revision = run_revision_pipeline(translation, req.preferred_terms, req.project_style)
    audit_result = run_audit_pipeline(req.text, revision, req.preferred_terms, req.project_style)
    final_text = run_finalization_pipeline(req.text, revision, audit_result, req.preferred_terms, req.project_style)

    return {
        "korean_revision": apply_highlights_to_korean_revision(korean_revision_raw),
        "translation": translation,
        "revision": revision,
        "audit": audit_result,
        "final_text": final_text,
        "copy_ready": final_text,
        "models": {
            "fast": MODEL_FAST,
            "translate": MODEL_TRANSLATE,
            "strong": MODEL_STRONG,
            "final": MODEL_FINAL,
        },
        "iterations": {
            "korean_revision": KOREAN_REVISION_ITERATIONS,
            "translation": TRANSLATION_ITERATIONS,
            "revision": REVISION_ITERATIONS,
            "audit": AUDIT_ITERATIONS,
            "final": FINAL_ITERATIONS,
        },
    }


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
