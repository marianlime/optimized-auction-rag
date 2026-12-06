"""
LLM bidding proxy, running Qwen locally through Ollama.

This emits the same actions as the deterministic proxy, so it drops into the
mechanism loop without the loop knowing the difference. The model does one job:
given a buyer profile and a list of candidate listings, choose the best bundle
by item id.

The contamination boundary is the important part of this file. The prompt
contains only:
  1. the buyer's natural-language profile
  2. the budget
  3. each candidate item's listing (name, description, reserve)

It never contains the hidden valuation, the interests list, the category or the
spec. The chosen bundle is then priced afterwards using the same value_bundle
call the deterministic proxy uses. So the only thing that differs between the
two proxies is which items get picked. Everything downstream is identical.

Raw picks are returned unfiltered. If the model names an item it was never
shown, that item is passed through and the validation gate catches it. It is
not quietly dropped here, because the rate at which that happens is itself a
result.

Uses stdlib urllib, so there is no extra dependency for talking to Ollama.
"""

import http.client
import json
import os
import time
import urllib.error
import urllib.request

from auction import config
from auction.valuation import value_bundle

ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["TARGET_BUNDLE", "CHECK"]},
        "item_ids": {"type": "array", "items": {"type": "integer"}},
        "reasoning": {"type": "string"},
    },
    "required": ["action", "item_ids"],
}


BUNDLES_SCHEMA = {
    "type": "object",
    "properties": {
        "bundles": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item_ids": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["item_ids"],
            },
        },
        "reasoning": {"type": "string"},
    },
    "required": ["bundles"],
}


def _endpoint() -> str:
    return config.OLLAMA_URL.rstrip("/")


def default_model() -> str:
    return config.DEFAULT_MODEL


def call_ollama_chat(messages, schema=ACTION_SCHEMA, model=None,
                     temperature=config.LLM_TEMPERATURE,
                     num_predict=config.LLM_NUM_PREDICT, seed=0, think=False,
                     num_ctx=config.LLM_NUM_CTX,
                     timeout=config.LLM_TIMEOUT_SECONDS,
                     retries=config.LLM_RETRIES):
    """POST to Ollama /api/chat (non-streaming). Returns the parsed response body.

    num_ctx is set explicitly: Ollama defaults to a 4096-token window, which
    silently truncates a full-catalogue prompt from the FRONT - dropping the
    system instructions and buyer profile and making the model bid blind. It
    must be large enough to hold the whole prompt for a fair full-catalogue
    condition.
    """
    payload = {
        "model": model or default_model(),
        "messages": messages,
        "stream": False,
        "think": think,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "seed": seed,
            "num_ctx": num_ctx,
        },
    }
    if schema is not None:
        payload["format"] = schema

    data = json.dumps(payload).encode("utf-8")

    # Ollama occasionally drops a connection mid-run (RemoteDisconnected),
    # which would otherwise kill a multi-hour sweep. Retry transient failures.
    last_exc = None
    for attempt in range(retries):
        req = urllib.request.Request(
            _endpoint() + "/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, http.client.RemoteDisconnected,
                ConnectionError, TimeoutError) as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))

    raise RuntimeError(
        f"Ollama request failed at {_endpoint()} after {retries} attempts "
        f"(is `ollama serve` up?): {last_exc}"
    ) from last_exc


def render_candidate_line(item) -> str:
    """One listing line the model sees. No sku, no spec, no valuation."""
    reserve = (item.get("reserve_cents") or 0) / 100
    return f"[{item['item_id']}] {item.get('name', '')} | {item.get('description', '')} | reserve £{reserve:.2f}"


def build_messages(bidder, candidate_items, max_bundle_size):
    budget = bidder["budget_cents"] / 100
    catalogue = "\n".join(render_candidate_line(item) for item in candidate_items)

    system = (
        "You are a procurement agent bidding in a combinatorial auction of "
        "surplus IT hardware for one specific buyer. From the catalogue shown, "
        f"choose the single best bundle of 1 to {max_bundle_size} items that fits "
        "the buyer's needs and budget. Rules: you may ONLY choose items from the "
        "list shown, referenced by their [id] number. Reply with a JSON object "
        '{"action", "item_ids", "reasoning"}. Use action "TARGET_BUNDLE" with the '
        'chosen item id integers, or "CHECK" with an empty item_ids list if nothing '
        "is a good fit."
    )
    user = (
        f"Buyer profile: {bidder['profile']}\n"
        f"Budget: £{budget:.2f}\n\n"
        f"Catalogue ({len(candidate_items)} items):\n{catalogue}\n\n"
        f"Select the best bundle of up to {max_bundle_size} items for this buyer."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _extract_json(content: str):
    content = content.strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(content[start:end + 1])
        raise


def parse_action(body, bidder, candidate_items):
    """Turn a raw Ollama response into a proxy action dict (deterministic-proxy shape).

    Also carries Ollama's token accounting, so the harness can measure the
    value-per-token of each condition (RAG shrinks the prompt; the question is
    what that buys in welfare terms).
    """
    tokens = {
        "prompt_tokens": body.get("prompt_eval_count", 0) or 0,
        "completion_tokens": body.get("eval_count", 0) or 0,
    }
    content = body.get("message", {}).get("content", "")
    try:
        obj = _extract_json(content)
    except (json.JSONDecodeError, ValueError):
        obj = {"action": "CHECK", "item_ids": [], "reasoning": "unparseable model output"}

    raw_ids = obj.get("item_ids") or []

    # Dedupe, preserve order; the gate handles the rest (hallucination, size, budget).
    seen, ids = set(), []
    for value in raw_ids:
        try:
            item_id = int(value)
        except (TypeError, ValueError):
            continue
        if item_id not in seen:
            seen.add(item_id)
            ids.append(item_id)

    # The action is inferred from whether items were chosen: the model often
    # mislabels a real selection as "CHECK" while still filling in item_ids.
    if not ids:
        return {
            "action": "CHECK",
            "bidder_id": bidder["bidder_id"],
            "question": obj.get("reasoning", "no suitable bundle chosen"),
            "llm_item_ids": ids,
            "llm_reasoning": obj.get("reasoning", ""),
            **tokens,
        }

    lookup = {item["item_id"]: item for item in candidate_items}
    resolved = [lookup[i] for i in ids if i in lookup]

    return {
        "action": "TARGET_BUNDLE",
        "bidder_id": bidder["bidder_id"],
        "item_ids": ids,  # raw picks, unfiltered - gate catches out-of-window ids
        "item_names": [item["name"] for item in resolved],
        "valuation_cents": value_bundle(bidder, resolved) if resolved else 0,
        "llm_item_ids": ids,
        "llm_reasoning": obj.get("reasoning", ""),
        **tokens,
    }


def llm_proxy_bid(bidder, candidate_items, max_bundle_size=config.MAX_BUNDLE_SIZE,
                  model=None, temperature=config.LLM_TEMPERATURE, seed=0,
                  timeout=config.LLM_TIMEOUT_SECONDS):
    messages = build_messages(bidder, candidate_items, max_bundle_size)
    body = call_ollama_chat(
        messages, model=model, temperature=temperature, seed=seed, timeout=timeout
    )
    return parse_action(body, bidder, candidate_items)


# --- Multi-bundle (XOR) bidding -------------------------------------------
# A bidder proposes several ALTERNATIVE bundles; the auctioneer awards at most
# one. This is the standard combinatorial-auction bidding language, and it
# lifts the welfare ceiling far above one-bundle-per-bidder.

def build_bundles_messages(bidder, candidate_items, max_bundle_size, n_bundles):
    budget = bidder["budget_cents"] / 100
    catalogue = "\n".join(render_candidate_line(item) for item in candidate_items)

    system = (
        "You are a procurement agent bidding in a combinatorial auction of surplus "
        "IT hardware for one specific buyer. Propose up to "
        f"{n_bundles} ALTERNATIVE bundles of 1 to {max_bundle_size} items each. "
        "The auctioneer will award you AT MOST ONE of them, so they must be genuinely "
        "different alternatives (not near-duplicates), ordered best first - if your "
        "first choice is unavailable, the next should still be a good outcome. "
        "Rules: only choose items from the list shown, by their [id] number. Reply with "
        'JSON {"bundles": [{"item_ids": [1,2]}, {"item_ids": [3]}], "reasoning": "..."}.'
    )
    user = (
        f"Buyer profile: {bidder['profile']}\n"
        f"Budget: £{budget:.2f}\n\n"
        f"Catalogue ({len(candidate_items)} items):\n{catalogue}\n\n"
        f"Propose up to {n_bundles} alternative bundles of up to {max_bundle_size} "
        "items each for this buyer, best first."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_bundles(body, bidder, candidate_items):
    """Parse a multi-bundle response into a list of bundle dicts (XOR alternatives)."""
    tokens = {
        "prompt_tokens": body.get("prompt_eval_count", 0) or 0,
        "completion_tokens": body.get("eval_count", 0) or 0,
    }
    content = body.get("message", {}).get("content", "")
    try:
        obj = _extract_json(content)
    except (json.JSONDecodeError, ValueError):
        obj = {"bundles": [], "reasoning": "unparseable model output"}

    lookup = {item["item_id"]: item for item in candidate_items}
    bundles = []
    seen_sets = set()

    for entry in obj.get("bundles") or []:
        raw = entry.get("item_ids") if isinstance(entry, dict) else entry
        if not raw:
            continue

        seen, ids = set(), []
        for value in raw:
            try:
                item_id = int(value)
            except (TypeError, ValueError):
                continue
            if item_id not in seen:
                seen.add(item_id)
                ids.append(item_id)

        if not ids:
            continue
        key = frozenset(ids)
        if key in seen_sets:  # drop duplicate alternatives
            continue
        seen_sets.add(key)

        resolved = [lookup[i] for i in ids if i in lookup]
        bundles.append({
            "item_ids": ids,  # raw - the gate catches out-of-window ids
            "item_names": [it["name"] for it in resolved],
            "valuation_cents": value_bundle(bidder, resolved) if resolved else 0,
        })

    return {
        "action": "TARGET_BUNDLES" if bundles else "CHECK",
        "bidder_id": bidder["bidder_id"],
        "bundles": bundles,
        "llm_reasoning": obj.get("reasoning", ""),
        **tokens,
    }


def llm_proxy_bundles(bidder, candidate_items,
                      max_bundle_size=config.MAX_BUNDLE_SIZE,
                      n_bundles=config.N_BUNDLES_XOR, model=None,
                      temperature=config.LLM_TEMPERATURE, seed=0,
                      timeout=config.LLM_TIMEOUT_SECONDS):
    messages = build_bundles_messages(bidder, candidate_items, max_bundle_size, n_bundles)
    body = call_ollama_chat(
        messages, schema=BUNDLES_SCHEMA, model=model, temperature=temperature,
        seed=seed, num_predict=config.LLM_NUM_PREDICT_XOR, timeout=timeout,
    )
    return parse_bundles(body, bidder, candidate_items)
