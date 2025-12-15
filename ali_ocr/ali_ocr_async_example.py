# -*- coding: utf-8 -*-
"""
阿里云OCR异步调用示例
演示如何正确使用异步方法
"""

import asyncio
from ali_ocr import Sample


async def test_async_ocr():
    """测试异步OCR"""
    print("开始异步OCR测试...")
    
    # 读取图片
    image_path = 'eng_test.jpg'
    with open(image_path, 'rb') as f:
        image_bytes = f.read()
    
    # 调用异步OCR
    result = await Sample.recognize_image_async(image_bytes, verbose=True)
    
    print(f"\n异步OCR完成，识别结果: {result.get('content', '')}")
    return result


async def test_multiple_async_ocr():
    """测试并发处理多个图片"""
    print("开始并发OCR测试...")
    
    image_paths = ['eng_test.jpg', 'eng_test.jpg', 'eng_test.jpg']  # 示例：处理多个图片
    
    # 创建异步任务列表
    tasks = []
    for image_path in image_paths:
        with open(image_path, 'rb') as f:
            image_bytes = f.read()
        tasks.append(Sample.recognize_image_async(image_bytes, verbose=False))
    
    # 并发执行所有任务
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    print(f"\n并发OCR完成，处理了 {len(results)} 个图片")
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            print(f"  图片 {i+1}: 失败 - {result}")
        else:
            print(f"  图片 {i+1}: 成功 - {result.get('content', '')[:50]}...")
    
    return results


if __name__ == '__main__':
    print("=" * 60)
    print("阿里云OCR异步调用示例")
    print("=" * 60)
    print()
    
    # 方式1: 测试单个图片的异步处理
    print("【方式1】单个图片异步处理:")
    result = asyncio.run(test_async_ocr())
    
    print("\n" + "=" * 60)
    
    # 方式2: 测试并发处理多个图片
    print("\n【方式2】并发处理多个图片:")
    results = asyncio.run(test_multiple_async_ocr())
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)

