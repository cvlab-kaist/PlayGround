"""Pipeline-specific validation errors."""


class PipelineValidationError(ValueError):
    """A stage input or model response violates a pipeline invariant."""
