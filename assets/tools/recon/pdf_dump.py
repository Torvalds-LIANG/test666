#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dump Lite3 official PDFs: page count, TOC, keyword hits with page numbers."""
import sys, os, json, re
import fitz  # pymupdf

ROOT = r"C:/Users/25504/Desktop/Lite3/02_Reference Materials ｜ 参考资料"
OUT = r"C:/Users/25504/Documents/lite3-arena-lab/assets/tools/recon/out"
os.makedirs(OUT, exist_ok=True)

PDFS = {
    "product": "Lite3 Pro Product Manual V1.0.8 ｜ 绝影Lite3专业版产品手册V1.0.8.pdf",
    "comm": "Lite3 Motion Host Communication Interface (beta) V1.0.7 ｜ 绝影Lite3运动主机通讯接口(beta) V1.0.7.pdf",
    "motion": "Lite3 Motion Development Manual (beta) V2.0.1 ｜ 绝影Lite3运动开发手册(beta)V2.0.1.pdf",
    "perception": "Lite3 Perception Development Manual (beta) U20 V2.2.3 ｜ 绝影Lite3感知开发手册(beta) U20 V2.2.3.pdf",
    "mount": "Lite3 Pro Rear Mounting Hole Diagram ｜ Lite3专业版背部安装孔示意图.pdf",
}

KEYS = {
    "product": ["尺寸", "重量", "速度", "续航", "相机", "深度", "超声", "IMU", "关节", "转矩", "电池",
                "爬坡", "越障", "工作温度", "防护", "计算", "Jetson", "RK3588", "载荷", "步态", "温度", "过温",
                "m/s", "kg", "Wh", "FOV", "分辨率", "帧率"],
    "comm": ["死区", "轴指令", "0x21010130", "0x0140", "0x0901", "0x0902", "0x0903", "上报", "频率",
             "32767", "6553", "12553", "9553", "超时", "心跳", "RobotStateUpload", "关节角", "速度指令",
             "自主模式", "0x21010C03", "0x0141", "0x0145", "ms", "Hz"],
    "motion": ["SDK", "Jetson", "RK3588", "1000", "1ms", "Sender", "Receiver", "力矩", "关节", "仿真",
               "x86_64", "aarch64", "CMake", "RobotData", "控制周期", "回零"],
    "perception": ["深度相机", "FOV", "分辨率", "帧率", "YOLO", "跟随", "识别", "ROS", "话题",
                   "RealSense", "D435", "D455", "安装", "角度", "内参", "外参", "Jetson", "Xavier", "NX",
                   "SDK", "深度图", "点云", "相机型号"],
    "mount": ["孔", "mm"],
}

for tag, fn in PDFS.items():
    path = os.path.join(ROOT, fn)
    if not os.path.exists(path):
        print(f"[MISS] {tag}: {path}")
        continue
    doc = fitz.open(path)
    n = doc.page_count
    print(f"\n{'='*70}\n[{tag}] {fn}\n pages={n}")
    toc = doc.get_toc()
    print(f" TOC entries={len(toc)}")
    for lvl, title, page in toc[:80]:
        print(f"   {'  '*(lvl-1)}{title}  -> p{page}")
    # keyword hits
    hits = {}
    pages_text = []
    for i in range(n):
        t = doc[i].get_text()
        pages_text.append(t)
        for k in KEYS[tag]:
            if k in t:
                hits.setdefault(k, []).append(i + 1)
    print(" KEYWORD PAGE-HITS (1-based):")
    for k in KEYS[tag]:
        if k in hits:
            pgs = hits[k]
            print(f"   {k:22s} p{pgs[:14]}{' ...' if len(pgs) > 14 else ''} (n={len(pgs)})")
    # dump full text for later reading
    with open(os.path.join(OUT, f"{tag}.txt"), "w", encoding="utf-8") as f:
        for i, t in enumerate(pages_text):
            f.write(f"\n\n########## PAGE {i+1} ##########\n")
            f.write(t)
    print(f" dumped -> out/{tag}.txt")
    doc.close()
