# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import unittest
from unittest.mock import patch

from inference.finish_reason import FinishReason
from inference.gemini import GeminiChatCompletion


class TestGeminiChatCompletion(unittest.TestCase):
    @patch("os.getenv", return_value="test_api_key")
    @patch("google.generativeai.GenerativeModel")
    def test_create_success(self, mock_model, mock_getenv):
        async def run_test():
            # Arrange
            mock_response = unittest.mock.MagicMock()
            mock_response.text = "Hello, world!"
            future = asyncio.Future()
            future.set_result(mock_response)
            mock_model.return_value.generate_content_async.return_value = future

            client = GeminiChatCompletion(
                model_name="gemini-3-flash", temperature=0.5
            )

            # Act
            finish_reason, result = await client.create([])

            # Assert
            self.assertEqual(finish_reason, FinishReason.STOPPED)
            self.assertEqual(result, "Hello, world!")

        asyncio.run(run_test())

    @patch("os.getenv", return_value="test_api_key")
    @patch("google.generativeai.GenerativeModel")
    def test_create_error(self, mock_model, mock_getenv):
        async def run_test():
            # Arrange
            future = asyncio.Future()
            future.set_exception(Exception("API error"))
            mock_model.return_value.generate_content_async.return_value = future

            client = GeminiChatCompletion(
                model_name="gemini-3-flash", temperature=0.5
            )

            # Act
            finish_reason, result = await client.create([])

            # Assert
            self.assertEqual(finish_reason, FinishReason.RETRYABLE_ERROR)
            self.assertEqual(result, "API error")

        asyncio.run(run_test())


if __name__ == "__main__":
    unittest.main()
