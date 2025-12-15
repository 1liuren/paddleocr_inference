#!/usr/bin/env python

# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import sys

from paddlex_hps_client import triton_request, utils
from tritonclient import grpc as triton_grpc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="+", type=str, required=True, help="输入文件路径，支持多个文件")
    parser.add_argument("--file-type", type=int, default=1, choices=[0, 1], help="文件类型，0表示PDF，1表示图片")
    parser.add_argument("--no-visualization", action="store_true")
    parser.add_argument("--url", type=str, default="10.10.50.55:8001")

    args = parser.parse_args()

    client = triton_grpc.InferenceServerClient(args.url)

    for file_path in args.files:
        print(f"Processing file: {file_path}")
        input_ = {"file": utils.prepare_input_file(file_path)}
        if args.file_type is not None:
            input_["fileType"] = args.file_type
        if args.no_visualization:
            input_["visualize"] = False
        output = triton_request(client, "ocr", input_)
        if output["errorCode"] != 0:
            print(f"Error code: {output['errorCode']}", file=sys.stderr)
            print(f"Error message: {output['errorMsg']}", file=sys.stderr)
            continue  # 跳过出错的文件，继续处理其他文件
        result = output["result"]
        for i, res in enumerate(result["ocrResults"]):
            print(res["prunedResult"])
            # 使用输入文件名加上ocr作为输出文件名
            import os
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            ocr_img_path = f"{base_name}_ocr.jpg"
            utils.save_output_file(res["ocrImage"], ocr_img_path)
            print(f"Output image saved at {ocr_img_path}")


if __name__ == "__main__":
    main()
