# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
from typing import Optional, Tuple

import google.generativeai as genai
from dotenv import load_dotenv

from inference.chat_completion import ChatCompletion, Message, Role
from inference.finish_reason import FinishReason


class GeminiChatCompletion(ChatCompletion):
    """
    Chat completion client for the Gemini API.
    """

    def __init__(self, model_name: str, temperature: float) -> None:
        load_dotenv()
        self.model_name = model_name
        self.temperature = temperature
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set.")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(self.model_name)

    async def __aenter__(self) -> "GeminiChatCompletion":
        return self

    async def create(
        self, conversation: list[Message]
    ) -> Tuple[FinishReason, Optional[str]]:
        """
        Sends the given conversation to the Gemini chat completions API.
        """
        contents = []
        for msg in conversation:
            role = "user" if msg.role == Role.USER else "model"
            contents.append({"role": role, "parts": [{"text": msg.text}]})

        try:
            response = await self.model.generate_content_async(
                contents,
                generation_config=genai.types.GenerationConfig(
                    temperature=self.temperature,
                ),
            )
            finish_reason = FinishReason.STOPPED
            result = response.text
        except Exception as e:
            finish_reason = FinishReason.RETRYABLE_ERROR
            result = str(e)

        return finish_reason, result
