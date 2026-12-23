---
title: "TeamoRouter"
description: "Configure TeamoRouter as a cloud AI provider for Nanocoder"
sidebar_order: 32
---

# TeamoRouter

[TeamoRouter](https://teamorouter.com/) lets you use models from multiple providers with one API key. Nanocoder connects through its OpenAI-compatible client.

## Setup

1. Create an API key in the [TeamoRouter dashboard](https://teamorouter.com/dashboard?tab=api-keys).
2. Run `/settings providers`, add a provider and select **TeamoRouter**. The wizard fills in the endpoint for you.
3. Enter your API key. Keep `glm-5.3` or choose from the models the wizard fetches with your key.

Use model IDs without a vendor prefix, such as `kimi-k3.1-pro` or `deepseek-v4-pro`. See the [public model catalog](https://api.teamorouter.com/v1/models/pricing) for available IDs.

## Manual configuration

Set `TEAMOROUTER_API_KEY` in your environment and reference it in your provider configuration:

```json
{
	"name": "TeamoRouter",
	"baseUrl": "https://api.teamorouter.com/v1",
	"apiKey": "${TEAMOROUTER_API_KEY}",
	"models": ["glm-5.3"]
}
```
