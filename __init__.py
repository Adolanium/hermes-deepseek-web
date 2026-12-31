"""DeepSeek Search & Fetch backend for Hermes' web_search and web_extract tools."""

from hermes_sdk import Plugin

from .provider import DeepSeekWebSearchProvider

plugin = Plugin()
plugin.provider(DeepSeekWebSearchProvider)
