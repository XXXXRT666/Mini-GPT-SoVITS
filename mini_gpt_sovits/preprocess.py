# SPDX-License-Identifier: Apache-2.0
"""Speech request to GPTSoVITSState: transcript-then-text phones and BERT features per sentence, and the reference clip's features."""

from __future__ import annotations

import base64
import binascii
import logging
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace

import torch

from mini_gpt_sovits.config import DEFAULT_GUIDANCE_RATES, MAX_FRONTEND_REQUESTS
from mini_gpt_sovits.encoders.bert import ChineseBertEncoder
from mini_gpt_sovits.encoders.bert_graph import host_int64_tensor
from mini_gpt_sovits.encoders.reference import (
    ReferenceAudio,
    ReferenceEncoder,
    ReferenceFeatures,
    copy_reference_features,
)
from mini_gpt_sovits.frontend.text_frontend import (
    FrontendLanguage,
    FrontendResult,
    TextFrontend,
    split_sentences,
)
from mini_gpt_sovits.sovits.config import FLOW_MATCHING_VERSIONS, SoVITSVersion
from mini_gpt_sovits.state import GPTSoVITSState, SentenceStream
from mini_gpt_sovits.t2s.runner import TextToSemanticState
from mini_gpt_sovits.utils.lru_cache import ComputeOnceCache


logger = logging.getLogger(__name__)


REQUEST_ERROR_PREFIX = "GPT-SoVITS request:"
SEED_BITS = 63


class RequestError(ValueError):
    """A request the server rejects with HTTP 400."""


# note (XXXXRT666): Chinese mode reads English spans as English and the rest as Chinese; Auto is accepted as the same mode
FRONTEND_LANGUAGES: dict[str, FrontendLanguage] = {
    "Auto": "zh",
    "Chinese": "zh",
    "English": "en",
}
DEFAULT_LANGUAGE = "Chinese"
# note (XXXXRT666): the speech API names no transcript language, so the transcript is read in the default mode
PROMPT_LANGUAGE: FrontendLanguage = FRONTEND_LANGUAGES[DEFAULT_LANGUAGE]
# note (XXXXRT666): the sampling and decode settings the released checkpoints are tuned for
DEFAULT_TOP_K = 15
DEFAULT_TOP_P = 1.0
DEFAULT_TEMPERATURE = 1.0
DEFAULT_REPETITION_PENALTY = 1.35
DEFAULT_SPEED = 1.0
DEFAULT_NOISE_SCALE = 0.5
# note (XXXXRT666): three hours at 25 semantic tokens per second across all sentences.
MAX_REQUEST_SEMANTIC_TOKENS = 270_000
# note (XXXXRT666): decode time grows linearly with the flow model's Euler steps
MAX_FLOW_STEPS = 128
FLOW_MATCHING_PARAMETERS = ("sample_steps", "cfg_rate")
# note (XXXXRT666): entries live on the stage's GPU; a 10 s v2 reference holds about 2.1 MB (mostly the spectrogram) and a transcript's BERT features about 0.5 MB
REFERENCE_CACHE_MAX_ITEMS = 256
REFERENCE_CACHE_MAX_BYTES = 128 * 1024 * 1024
PROMPT_CACHE_MAX_ITEMS = 256
PROMPT_CACHE_MAX_BYTES = 64 * 1024 * 1024
# note (XXXXRT666): four short sentences share one small decode graph. Serializing the first one added 50 ms to the full response on H200.
SMALL_DOCUMENT_SENTENCES = 4


@dataclass(frozen=True, kw_only=True)
class GPTSoVITSRequest:
    """Validated request fields. V5 leaves omitted flow_steps to the vocoder, which knows the device and precision."""

    text: str
    split_sentences: bool
    language: FrontendLanguage
    prompt_text: str
    reference_audio_source: str
    top_k: int
    top_p: float
    temperature: float
    repetition_penalty: float
    seed: int | None
    max_new_tokens: int
    speed: float
    noise_scale: float | None
    flow_steps: int | None
    guidance_rate: float | None
    stream: bool


def number_parameter(values: Mapping[str, object], field_name: str, default: float) -> float:
    """The number under field_name, or default when it is absent; NaN, infinities and integers past the float range are rejected."""
    value = values.get(field_name)
    if value is None:
        return default
    elif (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not -sys.float_info.max <= value <= sys.float_info.max
    ):
        raise RequestError(f"{REQUEST_ERROR_PREFIX} {field_name} must be a finite number")
    else:
        return float(value)


def optional_integer_parameter(values: Mapping[str, object], field_name: str) -> int | None:
    value = values.get(field_name)
    if value is None:
        return None
    elif isinstance(value, bool) or not isinstance(value, int):
        raise RequestError(f"{REQUEST_ERROR_PREFIX} {field_name} must be an integer")
    else:
        return value


def integer_parameter(values: Mapping[str, object], field_name: str, default: int) -> int:
    value = optional_integer_parameter(values, field_name)
    return default if value is None else value


def mapping_parameter(values: Mapping[str, object], field_name: str) -> Mapping[str, object]:
    value = values.get(field_name)
    if value is None:
        return {}
    elif not isinstance(value, Mapping):
        raise RequestError(f"{REQUEST_ERROR_PREFIX} {field_name} must be an object")
    else:
        return value


def decode_audio_data_uri(value: str) -> bytes | None:
    """The bytes of a base64 data URI; None for anything else, such as a path."""
    if not value.startswith("data:"):
        return None
    else:
        header, separator, payload = value.partition(",")
    if not separator or ";base64" not in header.lower() or not payload:
        raise RequestError(f"{REQUEST_ERROR_PREFIX} invalid base64 audio data URI")
    else:
        try:
            return base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as error:
            raise RequestError(f"{REQUEST_ERROR_PREFIX} invalid base64 audio data URI") from error


def parse_request(body: Mapping[str, object], sovits_version: SoVITSVersion) -> GPTSoVITSRequest:
    """Validate an OpenAI-style speech request: input text, ref_audio (a server path or a base64 data URI) with its transcript ref_text, language and sampling fields.

    Every number must be finite. The vocoder fields may sit at the top level or under stage_params.vocoder: noise_scale for the v2 family, sample_steps and cfg_rate for V5; split_sentences may sit under stage_params.preprocessing.
    """
    text = body.get("input")
    audio_source = body.get("ref_audio")
    prompt_text = body.get("ref_text")
    if not isinstance(text, str):
        raise RequestError(f"{REQUEST_ERROR_PREFIX} the input text must be a string")
    elif not isinstance(audio_source, str) or not audio_source:
        raise RequestError(f"{REQUEST_ERROR_PREFIX} ref_audio is required")
    elif not isinstance(prompt_text, str) or not prompt_text.strip():
        raise RequestError(f"{REQUEST_ERROR_PREFIX} the reference transcript (ref_text) is required")
    else:
        pass
    language = body.get("language")
    if language is None:
        language = DEFAULT_LANGUAGE
    elif not isinstance(language, str) or language not in FRONTEND_LANGUAGES:
        raise RequestError(
            f"{REQUEST_ERROR_PREFIX} language must be one of {', '.join(FRONTEND_LANGUAGES)}; got {language!r}"
        )
    else:
        pass
    speed = number_parameter(body, "speed", DEFAULT_SPEED)
    max_new_tokens = integer_parameter(body, "max_new_tokens", MAX_REQUEST_SEMANTIC_TOKENS)
    stage_parameters = mapping_parameter(body, "stage_params")
    preprocessing = mapping_parameter(stage_parameters, "preprocessing")
    should_split = preprocessing.get("split_sentences", body.get("split_sentences", True))
    stream = body.get("stream", False)
    if not 1 <= max_new_tokens <= MAX_REQUEST_SEMANTIC_TOKENS:
        raise RequestError(f"{REQUEST_ERROR_PREFIX} max_new_tokens must be in [1, {MAX_REQUEST_SEMANTIC_TOKENS}]")
    elif not isinstance(should_split, bool):
        raise RequestError(f"{REQUEST_ERROR_PREFIX} split_sentences must be a boolean")
    elif not isinstance(stream, bool):
        raise RequestError(f"{REQUEST_ERROR_PREFIX} stream must be a boolean")
    else:
        pass
    vocoder_parameters = {
        name: body[name] for name in ("noise_scale", *FLOW_MATCHING_PARAMETERS) if body.get(name) is not None
    } | dict(mapping_parameter(stage_parameters, "vocoder"))
    if sovits_version in FLOW_MATCHING_VERSIONS:
        unused_parameter_names = ["noise_scale"]
        noise_scale = None
        flow_steps = optional_integer_parameter(vocoder_parameters, "sample_steps")
        guidance_rate = number_parameter(vocoder_parameters, "cfg_rate", DEFAULT_GUIDANCE_RATES[sovits_version])
    else:
        unused_parameter_names = list(FLOW_MATCHING_PARAMETERS)
        noise_scale = number_parameter(vocoder_parameters, "noise_scale", DEFAULT_NOISE_SCALE)
        flow_steps = None
        guidance_rate = None
    rejected_parameter_names = [name for name in unused_parameter_names if vocoder_parameters.get(name) is not None]
    if rejected_parameter_names:
        raise RequestError(
            f"{REQUEST_ERROR_PREFIX} {sovits_version} checkpoints do not take {', '.join(rejected_parameter_names)}"
        )
    elif speed <= 0.0:
        raise RequestError(f"{REQUEST_ERROR_PREFIX} speed must be > 0")
    elif noise_scale is not None and noise_scale < 0.0:
        raise RequestError(f"{REQUEST_ERROR_PREFIX} noise_scale must be >= 0")
    elif flow_steps is not None and not 1 <= flow_steps <= MAX_FLOW_STEPS:
        raise RequestError(f"{REQUEST_ERROR_PREFIX} sample_steps must be in [1, {MAX_FLOW_STEPS}]")
    elif guidance_rate is not None and guidance_rate < 0.0:
        raise RequestError(f"{REQUEST_ERROR_PREFIX} cfg_rate must be >= 0")
    else:
        pass
    seed = optional_integer_parameter(body, "seed")
    top_k = integer_parameter(body, "top_k", DEFAULT_TOP_K)
    top_p = number_parameter(body, "top_p", DEFAULT_TOP_P)
    temperature = number_parameter(body, "temperature", DEFAULT_TEMPERATURE)
    repetition_penalty = number_parameter(body, "repetition_penalty", DEFAULT_REPETITION_PENALTY)
    if top_k < 1:
        raise RequestError(f"{REQUEST_ERROR_PREFIX} top_k must be >= 1")
    elif not 0.0 < top_p <= 1.0:
        raise RequestError(f"{REQUEST_ERROR_PREFIX} top_p must be in (0, 1]")
    elif temperature < 0.0:
        raise RequestError(f"{REQUEST_ERROR_PREFIX} temperature must be >= 0")
    elif repetition_penalty <= 0.0:
        raise RequestError(f"{REQUEST_ERROR_PREFIX} repetition_penalty must be > 0")
    elif seed is not None and not 0 <= seed < 2**SEED_BITS:
        raise RequestError(f"{REQUEST_ERROR_PREFIX} seed must be in [0, 2**{SEED_BITS})")
    else:
        pass
    return GPTSoVITSRequest(
        text=text,
        split_sentences=should_split,
        language=FRONTEND_LANGUAGES[language],
        prompt_text=prompt_text,
        reference_audio_source=audio_source,
        top_k=top_k,
        top_p=top_p,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        seed=seed,
        max_new_tokens=max_new_tokens,
        speed=speed,
        noise_scale=noise_scale,
        flow_steps=flow_steps,
        guidance_rate=guidance_rate,
        stream=stream,
    )


@dataclass(frozen=True, kw_only=True)
class PromptFeatures:
    """The reference transcript's phone ids and their features [bert_feature_size, phones] in BERT's dtype."""

    phone_ids: tuple[int, ...]
    bert_features: torch.Tensor


@dataclass(frozen=True)
class EncodedTexts:
    """Sentences and their features [bert_feature_size, phones], one sentence after the other."""

    targets: list[FrontendResult]
    features: torch.Tensor
    prompt: PromptFeatures | None = None
    reference: ReferenceFeatures | None = None


class GPTSoVITSPreprocessor:
    """Speech request to GPTSoVITSState: transcript-then-text phones and BERT features, and the reference clip's features.

    With reference_cache, the transcript's phones and BERT features and the clip's features are reused across requests that send the same transcript or the same audio; concurrent requests for one entry compute it once.
    """

    def __init__(
        self,
        *,
        frontend: TextFrontend,
        bert_encoder: ChineseBertEncoder,
        reference_encoder: ReferenceEncoder,
        sovits_version: SoVITSVersion,
        device: torch.device,
        reference_cache: bool,
    ) -> None:
        self.frontend = frontend
        self.bert_encoder = bert_encoder
        self.reference_encoder = reference_encoder
        self.sovits_version = sovits_version
        self.device = device
        if device.type == "cuda" and torch.version.hip is None:
            # note (XXXXRT666): the vocoder queues long batches on its own stream, so give the frontend its own stream too.
            self.stream: torch.cuda.Stream | None = torch.cuda.Stream(device=device)
            self.stream.wait_stream(torch.cuda.current_stream(device))
        else:
            self.stream = None
        if reference_cache:
            self.prompt_cache: ComputeOnceCache[PromptFeatures] | None = ComputeOnceCache(
                max_items=PROMPT_CACHE_MAX_ITEMS, max_bytes=PROMPT_CACHE_MAX_BYTES
            )
            self.reference_cache: ComputeOnceCache[ReferenceFeatures] | None = ComputeOnceCache(
                max_items=REFERENCE_CACHE_MAX_ITEMS, max_bytes=REFERENCE_CACHE_MAX_BYTES
            )
        else:
            self.prompt_cache = None
            self.reference_cache = None

    def encode_prompt(self, prompt_text: str) -> PromptFeatures:
        prompt = self.frontend.process(self.frontend.prepare_prompt_text(prompt_text), PROMPT_LANGUAGE)
        return PromptFeatures(
            phone_ids=tuple(prompt.phone_ids),
            bert_features=self.bert_encoder.phone_features(prompt.segments),
        )

    def prompt_features(self, prompt_text: str, encoded: PromptFeatures | None = None) -> PromptFeatures:
        def compute() -> PromptFeatures:
            return encoded if encoded is not None else self.encode_prompt(prompt_text)

        if self.prompt_cache is None:
            return compute()
        else:
            # note (XXXXRT666): the preprocessor only concatenates the cached features into new tensors, so a hit needs no copy
            return self.prompt_cache.get_or_compute(prompt_text, compute)

    def reference_features(self, source: str) -> ReferenceFeatures:
        audio = ReferenceAudio(source=source, audio_bytes=decode_audio_data_uri(source))

        def compute() -> ReferenceFeatures:
            return self.reference_encoder.encode(*audio.load())

        if self.reference_cache is None:
            return compute()
        return copy_reference_features(self.reference_cache.get_or_compute(audio.cache_key(), compute))

    def encode_waiting_references(self, sources: list[str]) -> dict[str, ReferenceFeatures]:
        """Batch only full queues of new voices. Small queues reach the decoder sooner one clip at a time."""
        if (
            len(sources) != MAX_FRONTEND_REQUESTS
            or len(set(sources)) != len(sources)
            or not self.reference_encoder.hubert_graphs
        ):
            return {}
        cache = self.reference_cache
        clips = []
        keys = []
        for source in sources:
            audio = ReferenceAudio(source=source, audio_bytes=decode_audio_data_uri(source))
            if cache is not None:
                key = audio.cache_key()
                if key in keys or cache.cache.get(key) is not None:
                    return {}
                keys.append(key)
            clips.append(audio)
        features = self.reference_encoder.encode_batch([audio.load() for audio in clips])
        if cache is not None:
            for key, value in zip(keys, features, strict=True):
                cache.cache.put(key, value)
        return dict(zip(sources, features, strict=True))

    def target_texts(self, request: GPTSoVITSRequest) -> list[str]:
        texts = split_sentences(request.text) if request.split_sentences else [request.text]
        # note (XXXXRT666): reject oversized later sentences before the first audio commits the HTTP response.
        return [self.frontend.prepare_target_text(text, request.language) for text in texts]

    def encode_texts(self, texts: list[str], language: FrontendLanguage) -> EncodedTexts:
        targets = self.frontend.process_batch(texts, language)
        segments = [segment for target in targets for segment in target.segments]
        return EncodedTexts(targets, self.bert_encoder.phone_features(segments))

    def encode_waiting_prompts(self, texts: list[str]) -> dict[str, PromptFeatures]:
        """Batch distinct uncached transcripts on the frontend thread."""
        unique = dict.fromkeys(texts)
        if len(unique) < 2:
            return {}
        cache = self.prompt_cache
        missing = [text for text in unique if cache is None or cache.cache.get(text) is None]
        if len(missing) < 2:
            return {}
        batch = self.encode_texts([self.frontend.prepare_prompt_text(t) for t in missing], PROMPT_LANGUAGE)
        lengths = [len(t.phone_ids) for t in batch.targets]
        # Each cache entry must own its storage so one long-lived voice cannot retain the entire batch.
        return {
            text: PromptFeatures(phone_ids=tuple(target.phone_ids), bert_features=features.clone())
            for text, target, features in zip(missing, batch.targets, batch.features.split(lengths, dim=1), strict=True)
        }

    def encode_waiting(self, requests: list[GPTSoVITSRequest]) -> list[EncodedTexts | None]:
        """Encode queued texts together by language. None leaves a request to prepare_batches."""
        encoded: list[EncodedTexts | None] = [None] * len(requests)
        if len(requests) < 2:
            return encoded
        groups: dict[FrontendLanguage, dict[int, list[str]]] = {}
        for index, request in enumerate(requests):
            try:
                texts = self.target_texts(request)
                # Leave long streams and everything behind them on the first-sentence path.
                if request.stream and len(texts) > SMALL_DOCUMENT_SENTENCES:
                    break
                groups.setdefault(request.language, {})[index] = texts
            except Exception:
                # note (XXXXRT666): prepare_batches meets the same error and fails only this request.
                pass
        for language, group in groups.items():
            if len(group) < 2:
                continue
            else:
                pass
            try:
                prompts = self.encode_waiting_prompts([requests[i].prompt_text for i in group])
                together = self.encode_texts([text for texts in group.values() for text in texts], language)
                references = self.encode_waiting_references([requests[i].reference_audio_source for i in group])
            except Exception:
                logger.exception("Encoding %d requests together failed; encoding them one by one", len(group))
                continue
            first_target = first_phone = 0
            for index, texts in group.items():
                targets = together.targets[first_target : first_target + len(texts)]
                phones = sum(len(target.phone_ids) for target in targets)
                encoded[index] = EncodedTexts(
                    targets,
                    together.features[:, first_phone : first_phone + phones],
                    prompts.get(requests[index].prompt_text),
                    references.get(requests[index].reference_audio_source),
                )
                first_target += len(texts)
                first_phone += phones
        return encoded

    def prepare_sentences(
        self,
        request: GPTSoVITSRequest,
        encoded: EncodedTexts,
        prompt: PromptFeatures,
        reference: ReferenceFeatures,
        start: int,
    ) -> list[TextToSemanticState]:
        targets, all_target_features = encoded.targets, encoded.features
        prompt_phone_count = len(prompt.phone_ids)
        sentence_phone_lengths = [prompt_phone_count + len(target.phone_ids) for target in targets]
        if len(targets) == 1:
            sentence_phone_tensors = (
                torch.tensor(
                    [*prompt.phone_ids, *targets[0].phone_ids],
                    dtype=torch.int64,
                    device="cpu",
                ).to(self.device, non_blocking=True),
            )
            sentence_bert_tensors = (torch.cat([prompt.bert_features, all_target_features], dim=1),)
        else:
            # note (XXXXRT666): pack phone ids and BERT slices into single batched H2D and GPU gather ops across all sentences.
            flat_phone_ids: list[int] = []
            bert_gather_indices: list[int] = []
            prompt_index_range = range(prompt_phone_count)
            target_offset = prompt_phone_count
            for target in targets:
                flat_phone_ids.extend(prompt.phone_ids)
                flat_phone_ids.extend(target.phone_ids)
                target_phone_count = len(target.phone_ids)
                bert_gather_indices.extend(prompt_index_range)
                bert_gather_indices.extend(range(target_offset, target_offset + target_phone_count))
                target_offset += target_phone_count
            packed_indices = (
                host_int64_tensor(flat_phone_ids + bert_gather_indices).view(2, -1).to(self.device, non_blocking=True)
            )
            all_phone_ids_tensor, bert_gather_tensor = packed_indices.unbind(0)
            sentence_phone_tensors = all_phone_ids_tensor.split(sentence_phone_lengths)
            combined_bert = torch.cat([prompt.bert_features, all_target_features], dim=1)
            sentence_bert_tensors = combined_bert.index_select(1, bert_gather_tensor).split(
                sentence_phone_lengths, dim=1
            )
        sentences = []
        for index in range(len(targets)):
            sentence_index = start + index
            seed = request.seed
            if sentence_index and seed is not None:
                seed = (seed + sentence_index) % (1 << SEED_BITS)
            else:
                pass
            sentences.append(
                TextToSemanticState(
                    phone_ids=sentence_phone_tensors[index],
                    bert_features=sentence_bert_tensors[index],
                    prompt_semantic_ids=reference.prompt_semantic_ids,
                    top_k=request.top_k,
                    top_p=request.top_p,
                    temperature=request.temperature,
                    repetition_penalty=request.repetition_penalty,
                    seed=seed,
                )
            )
        return sentences

    def prepare_batches(
        self, request: GPTSoVITSRequest, *, stream_first: bool, encoded: EncodedTexts | None = None
    ) -> Iterator[GPTSoVITSState]:
        """The request's state; with stream_first and a long document, first a copy holding just the first sentence, then the full state once the rest are ready."""
        # note (XXXXRT666): the frontend, BERT, the audio decoder and the reference encoder reject text and clips they cannot use with ValueError
        try:
            prompt = self.prompt_features(request.prompt_text, encoded.prompt if encoded is not None else None)
            texts = self.target_texts(request) if encoded is None else []
            if encoded is not None and encoded.reference is not None:
                reference = copy_reference_features(encoded.reference)
            else:
                reference = self.reference_features(request.reference_audio_source)
            stream_first = stream_first and len(texts) > SMALL_DOCUMENT_SENTENCES
            if encoded is None:
                encoded = self.encode_texts(texts[:1] if stream_first else texts, request.language)
            else:
                pass
            sentences = self.prepare_sentences(request, encoded, prompt, reference, 0)
        except RequestError:
            raise
        except ValueError as error:
            raise RequestError(f"{REQUEST_ERROR_PREFIX} {error}") from error
        state = GPTSoVITSState(
            sentences=sentences,
            split_sentences=request.split_sentences,
            max_new_tokens=request.max_new_tokens,
            prompt_phone_count=len(prompt.phone_ids),
            reference_spectrogram=reference.reference_spectrogram,
            # note (XXXXRT666): V5 conditions the reference on both the clip and the transcript's phones.
            vocoder_reference_key=(
                f"{reference.cache_id}:{prompt.phone_ids}" if reference.cache_id is not None else None
            ),
            speaker_embedding=reference.speaker_embedding,
            speed=request.speed,
            noise_scale=request.noise_scale,
            reference_mel=reference.reference_mel,
            flow_steps=request.flow_steps,
            guidance_rate=request.guidance_rate,
        )
        if stream_first:
            state.stream = SentenceStream()
            yield replace(state)
            try:
                encoded = self.encode_texts(texts[1:], request.language)
                state.sentences = sentences + self.prepare_sentences(request, encoded, prompt, reference, 1)
            except ValueError as error:
                raise RequestError(f"{REQUEST_ERROR_PREFIX} {error}") from error
            state.ready_sentences = 1
        else:
            pass
        yield state
