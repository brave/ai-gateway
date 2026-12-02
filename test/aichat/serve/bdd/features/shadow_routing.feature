Feature: Shadow model mirroring
  A model may declare a shadow_model whose model_id mirrors the deployment's
  traffic to a candidate model via LiteLLM's silent experiments. The router
  entry carries the candidate as silent_model so every primary request is
  mirrored without affecting the user-facing response.

  Scenario: Configured shadow model is wired into the router entry
    Given model "premium-llm" is configured with shadow model "vllm-candidate"
    When the router entry is built for model "premium-llm"
    Then the router entry silent_model is "vllm-candidate"

  Scenario: Model without a shadow model mirrors nothing
    Given model "plain-llm" has no shadow model configured
    When the router entry is built for model "plain-llm"
    Then the router entry has no silent_model

  Scenario: Unknown shadow model is ignored
    Given model "premium-llm" is configured with unknown shadow model "ghost-model"
    When the router entry is built for model "premium-llm"
    Then the router entry has no silent_model

  Scenario: Pool deployments propagate the shadow model
    Given model "premium-llm" is pooled and configured with shadow model "vllm-candidate"
    When the router entry is built for model "premium-llm"
    Then every router entry silent_model is "vllm-candidate"
