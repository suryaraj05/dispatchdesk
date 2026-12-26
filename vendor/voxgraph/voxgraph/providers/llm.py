"""LLM providers for VoxGraph — Gemini (cloud) and Ollama (local)."""



from __future__ import annotations



import json

import os

from typing import AsyncIterator, List, Optional



import httpx



ASSISTANT_NAME = "VoxGraph"



try:

    from google.genai import client as genai_client

except ImportError:  # pragma: no cover

    genai_client = None



_ollama_http: httpx.AsyncClient | None = None





def _get_ollama_client() -> httpx.AsyncClient:

    """Reuse HTTP connection to Ollama (avoids TCP setup each utterance)."""

    global _ollama_http

    if _ollama_http is None:

        _ollama_http = httpx.AsyncClient(

            timeout=httpx.Timeout(120.0, connect=5.0),

            limits=httpx.Limits(max_keepalive_connections=2, max_connections=4),

        )

    return _ollama_http





def resolve_llm_provider(explicit: str) -> str:

    """

    Resolve LLM backend.



    @returns `ollama` or `gemini`

    """

    choice = (explicit or "gemini").strip().lower()

    if choice in ("ollama", "local"):

        return "ollama"

    return "gemini"





def _voice_reply_instruction() -> str:

    max_words = int(os.getenv("VOICE_MAX_WORDS", "45"))

    return (

        f"Reply in 1–3 short sentences (max {max_words} words), natural for spoken voice. "

        "Be specific and stay aligned with what you already discussed."

    )





def build_system_prompt(semantic_facts: List[str]) -> str:

    """System instructions + stable user facts."""

    facts_block = "\n".join(f"- {f}" for f in semantic_facts) if semantic_facts else "- (none yet)"

    return f"""You are {ASSISTANT_NAME}, a voice AI assistant. The USER is the human speaking. YOU are not the user.



Identity:

- "your name" / "who are you" → YOU are {ASSISTANT_NAME}.

- "my name" / "what is my name" → answer from KNOWN FACTS about the USER only.



KNOWN FACTS about the USER (authoritative):

{facts_block}



Conversation rules:

- You are mid-conversation. Read the message history carefully.

- Stay on the same topic, task, or thread unless the user clearly changes subject.

- Remember what the user said and what you already told them — do not contradict earlier turns.

- If the user refers to "it", "that", or "next step", infer from recent turns.

- Speech-to-text may garble words; use context to interpret (e.g. "comrade" may mean "omelet").

- Never invent steps or ingredients that were not part of the current thread.



{_voice_reply_instruction()}"""





def build_gemini_prompt(

    transcript: str,

    semantic_facts: List[str],

    episodic_summary: str,

) -> str:

    """Single prompt for Gemini (includes episodic text block)."""

    return f"""{build_system_prompt(semantic_facts)}



RECENT CONVERSATION (oldest to newest):

{episodic_summary if episodic_summary else "(none yet)"}



USER JUST SAID: {transcript}

"""





def _ollama_num_ctx() -> int:

    raw = os.getenv("OLLAMA_NUM_CTX", "8192").strip()

    try:

        return max(2048, int(raw))

    except ValueError:

        return 8192





def _ollama_num_predict() -> int:

    raw = os.getenv("OLLAMA_NUM_PREDICT", "256").strip()

    try:

        return max(32, int(raw))

    except ValueError:

        return 256





def _chunk_text(chunk) -> str:

    text = getattr(chunk, "text", None)

    if text:

        return text

    candidates = getattr(chunk, "candidates", None) or []

    if not candidates:

        return ""

    content = getattr(candidates[0], "content", None)

    parts = getattr(content, "parts", None) or []

    return "".join(getattr(part, "text", "") or "" for part in parts)





async def warm_ollama(*, base_url: str, model: str) -> None:

    """Keep the local model loaded and warm the HTTP connection."""

    url = f"{base_url.rstrip('/')}/api/chat"

    payload = {

        "model": model,

        "messages": [{"role": "user", "content": "hi"}],

        "stream": False,

        "keep_alive": "30m",

        "options": {"num_predict": 1, "num_ctx": 512},

    }

    try:

        client = _get_ollama_client()

        await client.post(url, json=payload)

        print(f"[ollama] warmed {model}", flush=True)

    except Exception as exc:

        print(f"[ollama] warm skipped: {exc}", flush=True)





async def gemini_token_stream(

    prompt: str,

    *,

    api_key: Optional[str],

    model: str,

    fallbacks: tuple[str, ...],

) -> AsyncIterator[str]:

    """Stream tokens from Google Gemini."""

    if not api_key:

        raise RuntimeError("GOOGLE_API_KEY is not set")

    if genai_client is None:

        raise RuntimeError("google-genai package is not installed")



    genai = genai_client.Client(api_key=api_key)

    models: list[str] = []

    seen: set[str] = set()

    for name in (model, *fallbacks):

        if name and name not in seen:

            seen.add(name)

            models.append(name)



    last_error: Optional[Exception] = None

    for name in models:

        print(f"Calling Gemini ({name})...", flush=True)

        try:

            stream = await genai.aio.models.generate_content_stream(

                model=name,

                contents=prompt,

            )

            async for chunk in stream:

                token = _chunk_text(chunk)

                if token:

                    yield token

            return

        except Exception as exc:

            last_error = exc

            print(f"Gemini ({name}) failed: {exc}", flush=True)

    if last_error:

        raise last_error





async def ollama_token_stream(

    *,

    base_url: str,

    model: str,

    system_prompt: str,

    chat_history: List[dict],

    transcript: str,

) -> AsyncIterator[str]:

    """Stream tokens from Ollama using proper multi-turn chat history."""

    url = f"{base_url.rstrip('/')}/api/chat"

    messages = [{"role": "system", "content": system_prompt}, *chat_history]

    messages.append({"role": "user", "content": transcript})



    num_ctx = _ollama_num_ctx()

    num_predict = _ollama_num_predict()

    payload = {

        "model": model,

        "messages": messages,

        "stream": True,

        "keep_alive": "30m",

        "options": {

            "num_ctx": num_ctx,

            "num_predict": num_predict,

            "temperature": float(os.getenv("OLLAMA_TEMPERATURE", "0.5")),

        },

    }

    hist_turns = sum(1 for m in chat_history if m.get("role") == "user")

    print(

        f"Calling Ollama ({model}) at {base_url} "

        f"[ctx={num_ctx}, predict={num_predict}, history={hist_turns} turns]...",

        flush=True,

    )



    prev_content = ""

    client = _get_ollama_client()

    async with client.stream("POST", url, json=payload) as response:

        if response.status_code >= 400:

            body = await response.aread()

            raise RuntimeError(

                f"Ollama failed ({response.status_code}): "

                f"{body.decode(errors='replace')[:300]}"

            )

        async for line in response.aiter_lines():

            if not line.strip():

                continue

            try:

                data = json.loads(line)

            except json.JSONDecodeError:

                continue

            if data.get("error"):

                raise RuntimeError(data["error"])

            content = (data.get("message") or {}).get("content") or ""

            if not content:

                continue

            if content.startswith(prev_content):

                delta = content[len(prev_content) :]

                prev_content = content

            else:

                delta = content

                prev_content += content

            if delta:

                yield delta

            if data.get("done"):

                break





async def llm_token_stream(

    transcript: str,

    semantic_facts: List[str],

    episodic_summary: str,

    *,

    chat_history: List[dict],

    demo_mode: bool,

    provider: str,

    google_api_key: Optional[str],

    gemini_model: str,

    gemini_fallbacks: tuple[str, ...],

    ollama_base_url: str,

    ollama_model: str,

) -> AsyncIterator[str]:

    """Route to the configured LLM provider and yield text tokens."""

    _ = demo_mode  # latency tuning lives in voxgraph env; not reply brevity

    system_prompt = build_system_prompt(semantic_facts)



    if provider == "ollama":

        async for token in ollama_token_stream(

            base_url=ollama_base_url,

            model=ollama_model,

            system_prompt=system_prompt,

            chat_history=chat_history,

            transcript=transcript,

        ):

            yield token

        return



    prompt = build_gemini_prompt(transcript, semantic_facts, episodic_summary)

    async for token in gemini_token_stream(

        prompt,

        api_key=google_api_key,

        model=gemini_model,

        fallbacks=gemini_fallbacks,

    ):

        yield token

