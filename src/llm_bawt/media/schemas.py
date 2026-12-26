"""Pydantic request/response models for the media generation API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class MediaGenerationRequest(BaseModel):
    """Request body for POST /v1/media/generations."""

    prompt: str = Field(..., description="Text prompt describing the desired media")
    original_prompt: Optional[str] = Field(
        default=None,
        description="User's text before prompt expansion; set only when `prompt` was expanded",
    )
    negative_prompt: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Things to avoid; only for providers whose capabilities set negative_prompt",
    )
    provider: Optional[str] = Field(
        default=None,
        description="Stable provider ID. The default model's provider when omitted.",
    )
    media_type: str = Field(
        default="video",
        description="Type of media to generate: 'video' or 'image'",
    )
    model: Optional[str] = Field(
        default=None,
        description="A model from the library. The default for this kind when omitted.",
    )
    calibration_generation: int | None = Field(default=None, ge=0, strict=True,
        description="One-use local calibration reservation generation; never an ordinary render bypass")
    source_image: Optional[str] = Field(
        default=None,
        description="Base64 data URI or URL used as a generation reference",
    )
    reference_generation_id: Optional[str] = Field(
        default=None,
        description="Existing generation whose stored output becomes the reference image",
    )
    aspect_ratio: Optional[str] = Field(
        default=None,
        description="Aspect ratio. Provider default is used when omitted.",
    )
    duration: Optional[float] = Field(
        default=5,
        ge=1,
        le=15,
        description="Video duration in seconds (1-15, default 5). Video only.",
    )
    resolution: Optional[str] = Field(
        default=None,
        description="Output resolution. Provider default is used when omitted.",
    )
    num_outputs: int = Field(
        default=1,
        ge=1,
        # Only one output is stored per generation; extra paid outputs would be discarded.
        le=1,
        description="Number of outputs to generate (only 1 is supported)",
    )


class PromptExpansionRequest(BaseModel):
    """Request body for POST /v1/media/prompts/expand."""

    prompt: str = Field(..., min_length=1, description="The user's short prompt")
    media_type: str = Field(default="video", description="Selects media.prompt_expansion.<media_type>")
    duration: Optional[float] = Field(default=None, ge=1, le=15)
    aspect_ratio: Optional[str] = Field(default=None)
    source_image: Optional[str] = Field(default=None, max_length=7_000_000,
        description="Optional reference image as a base64 data URI for visual prompt expansion")


class PromptExpansionResponse(BaseModel):
    prompt: str = Field(..., description="Expanded, model-ready prompt")
    original_prompt: str
    model: str = Field(..., description="Model that expanded it (global maintenance_model)")
    template_key: str


class MediaOutput(BaseModel):
    """A single generated media output."""

    file_path: Optional[str] = Field(default=None, description="Relative path in blob storage")
    thumbnail_path: Optional[str] = Field(default=None, description="Relative path to poster frame")
    file_size_bytes: Optional[int] = Field(default=None, description="File size in bytes")
    mime_type: Optional[str] = Field(default=None, description="MIME type of the media file")
    content_url: Optional[str] = Field(default=None, description="URL to stream the media content")
    thumbnail_url: Optional[str] = Field(default=None, description="URL to serve the poster frame")
    width: Optional[int] = Field(default=None, description="Media width in pixels")
    height: Optional[int] = Field(default=None, description="Media height in pixels")
    actual_duration: Optional[float] = Field(default=None, description="Actual duration in seconds")


class MediaGenerationResponse(BaseModel):
    """Response for a media generation job."""

    id: str = Field(..., description="Generation ID (prefixed with 'gen_')")
    status: str = Field(..., description="Job status: pending|processing|completed|failed")
    media_type: str = Field(..., description="Type of media: video or image")
    prompt: str = Field(..., description="Prompt sent to the provider")
    original_prompt: Optional[str] = Field(default=None, description="User's text before prompt expansion")
    negative_prompt: Optional[str] = Field(default=None, description="User's things-to-avoid text, if any")
    revised_prompt: Optional[str] = Field(default=None, description="Provider-revised prompt")
    progress: int = Field(default=0, description="Progress percentage 0-100")
    outputs: list[MediaOutput] = Field(default_factory=list, description="Generated outputs (populated when completed)")
    provider: Optional[str] = Field(default=None, description="Provider name (e.g. 'xai')")
    model: Optional[str] = Field(default=None, description="Model used for generation")
    aspect_ratio: Optional[str] = Field(default=None, description="Requested aspect ratio")
    duration: Optional[float] = Field(default=None, description="Requested duration (video)")
    resolution: Optional[str] = Field(default=None, description="Requested resolution")
    error: Optional[str] = Field(default=None, description="Error message if failed")
    created_at: Optional[str] = Field(default=None, description="ISO 8601 creation timestamp")
    completed_at: Optional[str] = Field(default=None, description="ISO 8601 completion timestamp")
    made_in_chat: bool = Field(default=False, description="A bot made it in chat: deleting it here leaves it in the chat")
    can_delete: bool = Field(default=True, description="Whether the person asking may delete it")


class MediaGenerationListResponse(BaseModel):
    """Paginated list of media generations."""

    items: list[MediaGenerationResponse] = Field(default_factory=list)
    total: int = Field(default=0)


class MediaProviderCapabilitiesResponse(BaseModel):
    """Provider options consumed by MCP and Studio clients."""

    provider: str
    label: str
    media_types: list[str]
    # From the library; a kind without models has no default.
    default_models: dict[str, str]
    models: dict[str, list[str]]
    image_input: bool = False
    aspect_ratios: dict[str, list[str]] = Field(default_factory=dict)
    resolutions: dict[str, list[str]] = Field(default_factory=dict)
    default_aspect_ratios: dict[str, str] = Field(default_factory=dict)
    default_resolutions: dict[str, str] = Field(default_factory=dict)
    durations: dict[str, list[int]] = Field(default_factory=dict)
    default_durations: dict[str, int] = Field(default_factory=dict)
    negative_prompt: bool = False
    # Its model list says what each model makes; without that, adding one takes a test picture.
    list_names_kinds: bool = True
    # The provider's page on models it is ending and what to use instead.
    retirement_url: str | None = None
    # False without the provider's API key or, for local video, its GPU service.
    configured: bool = True
    # Why the provider is off, in plain words; None when it can run.
    unavailable_reason: str | None = None


class MediaProviderListResponse(BaseModel):
    providers: list[MediaProviderCapabilitiesResponse] = Field(default_factory=list)
    default_provider: str = "grok"


class MediaModelResponse(BaseModel):
    """One picture or video model in the library."""

    id: int
    kind: str
    provider: str
    model_id: str
    display_name: str
    # Takes a picture to start from; None when the provider doesn't say.
    image_input: bool | None = None
    price_usd: float | None = None
    # How long one takes here, measured; None until something was made.
    seconds: float | None = None
    shutdown_date: str | None = None
    # The provider no longer offers it.
    gone: bool = False


class MediaModelLibraryResponse(BaseModel):
    models: list[MediaModelResponse] = Field(default_factory=list)
    # Kind -> the id of the model generate_image, selfies and Studio use.
    defaults: dict[str, int | None] = Field(default_factory=dict)


class ListedMediaModelResponse(BaseModel):
    """One model the provider's key can use."""

    model_id: str
    display_name: str
    image_input: bool | None = None
    price_usd: float | None = None
    shutdown_date: str | None = None
    # Already in the library.
    added: bool = False
    # Made a test picture before, or the provider's list already says what it makes.
    proven: bool = False
    seconds: float | None = None


class ListedMediaModelsResponse(BaseModel):
    models: list[ListedMediaModelResponse] = Field(default_factory=list)


class MediaModelRef(BaseModel):
    kind: Literal["image", "video"]
    provider: str
    model_id: str = Field(min_length=1, max_length=200)


class MediaModelAdd(MediaModelRef):
    make_default: bool = False


class MediaModelPatch(BaseModel):
    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    is_default: Literal[True] | None = None


class MediaModelTestResponse(BaseModel):
    ok: bool
    # Why it failed, in plain words.
    message: str | None = None
    seconds: float | None = None
    # The photo sent and the picture that came back, as data URLs.
    sample: str | None = None
    result: str | None = None
