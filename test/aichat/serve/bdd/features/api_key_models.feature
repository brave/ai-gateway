Feature: Bravebot model listing on the API-key host
  The API-key host serves the bravebot model list at /v1/models.
  Only models tagged for the bravebot product are listed, and the
  host gate admits /v1/models alongside chat completions.

  Scenario: Only models tagged for bravebot are listed
    Given a model "bravebot-model" tagged for product "bravebot"
    And a model "leo-only-model" tagged for product "leo"
    When the bravebot models are listed
    Then the bravebot list contains model "bravebot-model"
    And the bravebot list does not contain model "leo-only-model"

  Scenario: Models without brave_products are not listed
    Given a model "untagged-model" with no brave products
    When the bravebot models are listed
    Then the bravebot list is empty

  Scenario: The API-key host admits the models path
    Given the API-key host is "keys.example.test"
    When a request for "/v1/models" arrives on the API-key host
    Then the host gate allows the request

  Scenario: The API-key host admits chat completions
    Given the API-key host is "keys.example.test"
    When a request for "/v1/chat/completions" arrives on the API-key host
    Then the host gate allows the request

  Scenario: The API-key host refuses other v1 paths
    Given the API-key host is "keys.example.test"
    When a request for "/v1/embeddings" arrives on the API-key host
    Then the host gate refuses the request with status 403
