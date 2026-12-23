Feature: Redis client selection
  The gateway builds a standalone or cluster GLIDE client from the Redis
  settings, created once at startup and closed on shutdown.

  Background:
    Given Redis is configured at host "cache.example" port 6380
    And no Redis client is open

  Scenario: Standalone mode is the default
    When the Redis client is opened
    Then a standalone client is created for "cache.example" port 6380
    And the client connects lazily without credentials

  Scenario: Cluster mode creates a cluster client
    Given Redis cluster mode is enabled
    When the Redis client is opened
    Then a cluster client is created for "cache.example" port 6380
    And the client connects lazily without credentials

  Scenario Outline: A configured password is sent as credentials
    Given Redis cluster mode is <mode>
    And the Redis password is "s3cret"
    When the Redis client is opened
    Then the client authenticates with password "s3cret"

    Examples:
      | mode     |
      | disabled |
      | enabled  |

  Scenario: Opening twice reuses the existing client
    When the Redis client is opened
    And the Redis client is opened
    Then exactly one client was created

  Scenario: No client is created without a host
    Given the Redis host is empty
    When the Redis client is opened
    Then no client was created
    And getting the Redis client fails as not initialized

  Scenario: Closing the client releases it
    When the Redis client is opened
    And the Redis client is closed
    Then the created client was closed
    And getting the Redis client fails as not initialized
