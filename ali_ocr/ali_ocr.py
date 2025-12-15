# -*- coding: utf-8 -*-
# This file is auto-generated, don't edit it. Thanks.
import os
import sys
import base64
import json
import asyncio
from typing import List, Optional

from alibabacloud_ocr_api20210707.client import Client as ocr_api20210707Client
from alibabacloud_credentials.client import Client as CredentialClient
from alibabacloud_tea_openapi import models as open_api_models
from alibabacloud_ocr_api20210707 import models as ocr_api_20210707_models
from alibabacloud_tea_util import models as util_models
from alibabacloud_tea_util.client import Client as UtilClient


class Sample:
    def __init__(self):
        pass

    @staticmethod
    def create_client() -> ocr_api20210707Client:
        """
        使用凭据初始化账号Client
        @return: Client
        @throws Exception
        """
        # 强烈建议使用环境变量注入 AK/SK，避免在代码库中硬编码密钥
        #
        # 支持的环境变量（任选其一）：
        # - ALIYUN_ACCESS_KEY_ID / ALIYUN_ACCESS_KEY_SECRET
        # - ALIBABA_CLOUD_ACCESS_KEY_ID / ALIBABA_CLOUD_ACCESS_KEY_SECRET
        access_key_id = (
            os.getenv("ALIYUN_ACCESS_KEY_ID")
            or os.getenv("ALIBABA_CLOUD_ACCESS_KEY_ID")
        )
        access_key_secret = (
            os.getenv("ALIYUN_ACCESS_KEY_SECRET")
            or os.getenv("ALIBABA_CLOUD_ACCESS_KEY_SECRET")
        )

        if not access_key_id or not access_key_secret:
            raise ValueError(
                "未检测到阿里云 AK/SK 环境变量。请设置 ALIYUN_ACCESS_KEY_ID / ALIYUN_ACCESS_KEY_SECRET "
                "（或 ALIBABA_CLOUD_ACCESS_KEY_ID / ALIBABA_CLOUD_ACCESS_KEY_SECRET）。"
            )

        config = open_api_models.Config(
            access_key_id=access_key_id,
            access_key_secret=access_key_secret,
        )
        # Endpoint 请参考 https://api.aliyun.com/product/ocr-api
        config.endpoint = f'ocr-api.cn-hangzhou.aliyuncs.com'
        return ocr_api20210707Client(config)

    @staticmethod
    def recognize_image(image_path: Optional[str] = None, image_url: Optional[str] = None, verbose: bool = False) -> dict:
        """
        简单的OCR识别示例（同步版本）
        
        Args:
            image_path: 本地图片路径（与image_url二选一）
            image_url: 图片URL地址（与image_path二选一）
            verbose: 是否打印详细信息
        
        Returns:
            OCR识别结果字典
        """
        client = Sample.create_client()
        recognize_general_request = ocr_api_20210707_models.RecognizeGeneralRequest()
        runtime = util_models.RuntimeOptions()
        
        # 设置图片参数：支持URL或本地图片base64编码

        with open(image_path, 'rb') as f:
            image_bytes = f.read()
            recognize_general_request = ocr_api_20210707_models.RecognizeGeneralRequest(body=image_bytes)


        
        try:
            # 调用OCR API
            response = client.recognize_general_with_options(recognize_general_request, runtime)
            # print(response)
            
            # 解析返回结果
            result = json.loads(response.body.data)
            
            # 仅在verbose模式下打印识别结果
            if verbose:
                print("=" * 50)
                print("OCR识别结果:")
                print("=" * 50)
                
                if 'content' in result:
                    print(f"识别文本: {result['content']}")
                
                if 'prism_wordsInfo' in result:
                    print(f"\n识别到的文字数量: {len(result['prism_wordsInfo'])}")
                    for i, word_info in enumerate(result['prism_wordsInfo'], 1):
                        word = word_info.get('word', '')
                        pos = word_info.get('pos', [])
                        print(f"  {i}. {word} (位置: {pos})")
            
            return result
            
        except Exception as error:
            # 错误处理
            if verbose:
                print(f"OCR识别失败: {error}")
                if hasattr(error, 'message'):
                    print(f"错误信息: {error.message}")
                if hasattr(error, 'data') and error.data:
                    print(f"诊断地址: {error.data.get('Recommend', '')}")
            raise
    
    @staticmethod
    async def recognize_image_async(image_bytes: bytes, verbose: bool = False) -> dict:
        """
        异步OCR识别
        
        Args:
            image_bytes: 图片字节数据
            verbose: 是否打印详细信息
        
        Returns:
            OCR识别结果字典
        """
        client = Sample.create_client()
        recognize_general_request = ocr_api_20210707_models.RecognizeGeneralRequest(body=image_bytes)
        runtime = util_models.RuntimeOptions()
        
        try:
            # 调用异步OCR API
            response = await client.recognize_general_with_options_async(recognize_general_request, runtime)
            
            # 解析返回结果
            result = json.loads(response.body.data)
            
            # 仅在verbose模式下打印识别结果
            if verbose:
                print("=" * 50)
                print("OCR识别结果:")
                print("=" * 50)
                
                if 'content' in result:
                    print(f"识别文本: {result['content']}")
                
                if 'prism_wordsInfo' in result:
                    print(f"\n识别到的文字数量: {len(result['prism_wordsInfo'])}")
                    for i, word_info in enumerate(result['prism_wordsInfo'], 1):
                        word = word_info.get('word', '')
                        pos = word_info.get('pos', [])
                        print(f"  {i}. {word} (位置: {pos})")
            
            return result
            
        except Exception as error:
            # 错误处理
            if verbose:
                print(f"OCR识别失败: {error}")
                if hasattr(error, 'message'):
                    print(f"错误信息: {error.message}")
                if hasattr(error, 'data') and error.data:
                    print(f"诊断地址: {error.data.get('Recommend', '')}")
            raise

    @staticmethod
    def main(
        args: List[str],
    ) -> None:
        # 简单示例：识别本地图片
        if len(args) > 0:
            image_path = args[0]
            Sample.recognize_image(image_path=image_path, verbose=True)
        else:
            print("使用方法: python ali_ocr.py <图片路径>")
            print("示例: python ali_ocr.py test.jpg")
            print("\n或者使用 recognize_image 方法:")
            print("  Sample.recognize_image(image_path='test.jpg', verbose=True)")
            print("\n或者使用异步方法:")
            print("  await Sample.recognize_image_async(image_bytes, verbose=True)")

    @staticmethod
    async def main_async(
        args: List[str],
    ) -> None:
        """异步示例：识别本地图片"""
        if len(args) > 0:
            image_path = args[0]
            with open(image_path, 'rb') as f:
                image_bytes = f.read()
            try:
                # 调用异步OCR API
                result = await Sample.recognize_image_async(image_bytes, verbose=True)
                return result
            except Exception as error:
                # 此处仅做打印展示，请谨慎对待异常处理，在工程项目中切勿直接忽略异常。
                print(f"异步OCR识别失败: {error}")
                if hasattr(error, 'message'):
                    print(f"错误 message: {error.message}")
                if hasattr(error, 'data') and error.data:
                    print(f"诊断地址: {error.data.get('Recommend')}")
                raise
        else:
            print("使用方法: await Sample.main_async(['图片路径'])")


if __name__ == '__main__':
    # 使用同步方法
    result = asyncio.run(Sample.main_async(['E:\gitlab_open\PaddleOCR\BDRC\paddleocr_data\images\I1KG811160005_0.jpg']))
    print(result)
