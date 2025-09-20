# cup_locator.py - 杯子位置标注器完整模块

# ===== 配置常量 =====
# 如果你想修改默认的测试图片，请修改下面这个常量
DEFAULT_TEST_IMAGE = "test_image.png"  # 默认测试图片路径

import numpy as np
import cv2
from PIL import Image
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass, field
import logging
from enum import Enum
import json
import os
import sys
from pathlib import Path

# ===== 数据结构定义 =====

class CupType(Enum):
    """杯子类型枚举"""
    OPAQUE = "opaque"
    TRANSPARENT = "transparent" 
    UNKNOWN = "unknown"

class PromptType(Enum):
    """SAM提示类型枚举"""
    POINT = "point"
    BOX = "box"
    MULTI_POINT = "multi_point"

@dataclass
class CupAnnotation:
    """杯子位置标注信息"""
    # 基础位置信息
    center_point: Tuple[int, int]                    # 主要提示点
    bounding_box: Tuple[int, int, int, int]          # 边界框 [x1, y1, x2, y2]
    
    # 检测元信息
    confidence: float                                # 置信度 [0-1]
    cup_type: CupType                               # 杯子类型
    detection_method: str                           # 检测方法
    
    # SAM提示增强
    prompt_points: List[Tuple[int, int]] = field(default_factory=list)     # 多个提示点
    negative_points: List[Tuple[int, int]] = field(default_factory=list)   # 负样本点
    prompt_type: PromptType = PromptType.POINT      # 推荐提示类型
    
    # 额外属性
    estimated_radius: Optional[int] = None          # 估计半径
    rim_points: List[Tuple[int, int]] = field(default_factory=list)        # 杯口边缘点
    base_points: List[Tuple[int, int]] = field(default_factory=list)       # 杯底点
    
    def to_dict(self) -> Dict:
        """转换为字典格式"""
        return {
            'center_point': self.center_point,
            'bounding_box': self.bounding_box,
            'confidence': self.confidence,
            'cup_type': self.cup_type.value,
            'detection_method': self.detection_method,
            'prompt_points': self.prompt_points,
            'negative_points': self.negative_points,
            'prompt_type': self.prompt_type.value,
            'estimated_radius': self.estimated_radius,
            'rim_points': self.rim_points,
            'base_points': self.base_points
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'CupAnnotation':
        """从字典创建对象"""
        return cls(
            center_point=tuple(data['center_point']),
            bounding_box=tuple(data['bounding_box']),
            confidence=data['confidence'],
            cup_type=CupType(data['cup_type']),
            detection_method=data['detection_method'],
            prompt_points=[tuple(p) for p in data.get('prompt_points', [])],
            negative_points=[tuple(p) for p in data.get('negative_points', [])],
            prompt_type=PromptType(data.get('prompt_type', 'point')),
            estimated_radius=data.get('estimated_radius'),
            rim_points=[tuple(p) for p in data.get('rim_points', [])],
            base_points=[tuple(p) for p in data.get('base_points', [])]
        )

# ===== 主要模块类 =====

class CupLocator:
    """杯子位置标注器 - 专门为SAM提供精确的位置标注"""
    
    def __init__(self, config: Dict = None):
        """初始化标注器"""
        self.config = config or self._default_config()
        self.logger = self._setup_logger()
        
        # 初始化检测器
        self._init_detectors()
        
    def _default_config(self) -> Dict:
        """默认配置"""
        return {
            # 检测器开关
            'enable_yolo': True,
            'enable_transparent_detection': True,
            'enable_geometric_fallback': True,
            
            # 检测参数
            'confidence_threshold': 0.3,
            'nms_iou_threshold': 0.5,
            'min_cup_area': 800,
            'max_cup_area': 50000,
            
            # 透明检测参数
            'edge_detection': {
                'canny_low': 30,
                'canny_high': 100,
                'hough_min_radius': 20,
                'hough_max_radius': 200,
                'hough_min_dist': 50
            },
            
            # SAM提示优化
            'generate_multi_points': True,
            'generate_negative_points': True,
            'rim_detection': True
        }
    
    def _setup_logger(self):
        """设置日志"""
        logger = logging.getLogger('CupLocator')
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    def _init_detectors(self):
        """初始化各种检测器"""
        # YOLO检测器
        self.yolo_available = False
        if self.config['enable_yolo']:
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO('yolov8n.pt')
                self.yolo_available = True
                self.logger.info("YOLO检测器初始化成功")
            except ImportError:
                self.logger.warning("YOLO不可用（ultralytics未安装），将跳过YOLO检测")
            except Exception as e:
                self.logger.warning(f"YOLO初始化失败: {e}")
    
    def locate_cups(self, image: Union[np.ndarray, str, Path]) -> List[CupAnnotation]:
        """
        主要接口：定位图像中的所有杯子
        
        Args:
            image: 输入图像（numpy数组或文件路径）
            
        Returns:
            List[CupAnnotation]: 杯子位置标注列表
        """
        # 图像预处理
        if isinstance(image, (str, Path)):
            if not os.path.exists(image):
                raise FileNotFoundError(f"图像文件不存在: {image}")
            image = np.array(Image.open(image).convert('RGB'))
        elif isinstance(image, np.ndarray):
            if len(image.shape) != 3 or image.shape[2] != 3:
                raise ValueError("图像必须是RGB格式的3维数组")
        else:
            raise TypeError("image参数必须是numpy数组或文件路径")
        
        self.logger.info(f"开始定位杯子，图像尺寸: {image.shape}")
        
        # 收集所有检测结果
        all_annotations = []
        
        # 1. YOLO检测不透明杯子
        if self.yolo_available:
            try:
                yolo_annotations = self._locate_opaque_cups(image)
                all_annotations.extend(yolo_annotations)
                self.logger.info(f"YOLO检测: {len(yolo_annotations)} 个")
            except Exception as e:
                self.logger.error(f"YOLO检测失败: {e}")
        
        # 2. 透明杯子检测
        if self.config['enable_transparent_detection']:
            try:
                transparent_annotations = self._locate_transparent_cups(image)
                all_annotations.extend(transparent_annotations)
                self.logger.info(f"透明检测: {len(transparent_annotations)} 个")
            except Exception as e:
                self.logger.error(f"透明检测失败: {e}")
        
        # 3. 几何特征兜底检测
        if self.config['enable_geometric_fallback']:
            try:
                geometric_annotations = self._locate_cups_geometric(image)
                all_annotations.extend(geometric_annotations)
                self.logger.info(f"几何检测: {len(geometric_annotations)} 个")
            except Exception as e:
                self.logger.error(f"几何检测失败: {e}")
        
        # 4. 后处理：去重、优化提示点
        final_annotations = self._post_process_annotations(all_annotations, image)
        
        self.logger.info(f"最终定位到 {len(final_annotations)} 个杯子")
        
        return final_annotations
    
    def _locate_opaque_cups(self, image: np.ndarray) -> List[CupAnnotation]:
        """使用YOLO检测不透明杯子"""
        annotations = []
        
        try:
            results = self.yolo_model(image, conf=self.config['confidence_threshold'], verbose=False)
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        
                        # 处理杯子类别 (COCO: 39=cup, 41=bowl)
                        if cls_id in [39, 41] and confidence > self.config['confidence_threshold']:
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                            center_x = (x1 + x2) // 2
                            center_y = (y1 + y2) // 2
                            
                            # 生成提示点
                            annotation = self._create_annotation(
                                center=(center_x, center_y),
                                bbox=(x1, y1, x2, y2),
                                confidence=confidence,
                                cup_type=CupType.OPAQUE,
                                method='yolo',
                                image=image
                            )
                            
                            annotations.append(annotation)
        
        except Exception as e:
            self.logger.error(f"YOLO检测错误: {e}")
        
        return annotations
    
    def _locate_transparent_cups(self, image: np.ndarray) -> List[CupAnnotation]:
        """检测透明杯子"""
        annotations = []
        
        # 方法1: 边缘增强检测
        try:
            edge_annotations = self._edge_enhanced_detection(image)
            annotations.extend(edge_annotations)
        except Exception as e:
            self.logger.error(f"边缘检测失败: {e}")
        
        # 方法2: 梯度边界检测
        try:
            gradient_annotations = self._gradient_boundary_detection(image)
            annotations.extend(gradient_annotations)
        except Exception as e:
            self.logger.error(f"梯度检测失败: {e}")
        
        return annotations
    
    def _edge_enhanced_detection(self, image: np.ndarray) -> List[CupAnnotation]:
        """边缘增强检测透明杯子"""
        annotations = []
        params = self.config['edge_detection']
        
        # 预处理
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 多阈值边缘检测
        edges_low = cv2.Canny(blurred, params['canny_low'], params['canny_high'])
        
        # 形态学增强
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges_enhanced = cv2.morphologyEx(edges_low, cv2.MORPH_CLOSE, kernel)
        
        # 霍夫圆检测
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=params['hough_min_dist'],
            param1=50,
            param2=30,
            minRadius=params['hough_min_radius'],
            maxRadius=params['hough_max_radius']
        )
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            
            for (x, y, r) in circles:
                # 验证透明杯特征
                if self._validate_transparent_features(image, x, y, r):
                    # 计算边界框
                    x1 = max(0, x - r)
                    y1 = max(0, y - r)
                    x2 = min(image.shape[1], x + r)
                    y2 = min(image.shape[0], y + r)
                    
                    # 基于边缘强度计算置信度
                    roi = edges_enhanced[y1:y2, x1:x2]
                    if roi.size > 0:
                        edge_density = np.sum(roi > 0) / (roi.shape[0] * roi.shape[1])
                        confidence = min(0.9, max(0.3, edge_density * 1.5))
                    else:
                        confidence = 0.3
                    
                    annotation = self._create_annotation(
                        center=(x, y),
                        bbox=(x1, y1, x2, y2),
                        confidence=confidence,
                        cup_type=CupType.TRANSPARENT,
                        method='edge_enhanced',
                        image=image,
                        radius=r
                    )
                    
                    annotations.append(annotation)
        
        return annotations
    
    def _gradient_boundary_detection(self, image: np.ndarray) -> List[CupAnnotation]:
        """基于梯度的边界检测"""
        annotations = []
        
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # 计算图像梯度
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # 自适应阈值确定边界
        threshold = np.percentile(gradient_magnitude, 88)
        boundary_mask = (gradient_magnitude > threshold).astype(np.uint8)
        
        # 形态学操作
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        boundary_mask = cv2.morphologyEx(boundary_mask, cv2.MORPH_CLOSE, kernel)
        boundary_mask = cv2.morphologyEx(boundary_mask, cv2.MORPH_OPEN, kernel)
        
        # 寻找轮廓
        contours, _ = cv2.findContours(boundary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.config['min_cup_area'] <= area <= self.config['max_cup_area']:
                
                # 计算最小外接圆
                (x, y), radius = cv2.minEnclosingCircle(contour)
                x, y, radius = int(x), int(y), int(radius)
                
                # 验证圆形度
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter ** 2)
                    
                    if circularity > 0.4:  # 足够圆形
                        # 计算边界框
                        x1 = max(0, x - radius)
                        y1 = max(0, y - radius)
                        x2 = min(image.shape[1], x + radius)
                        y2 = min(image.shape[0], y + radius)
                        
                        # 基于梯度强度计算置信度
                        roi_gradient = gradient_magnitude[y1:y2, x1:x2]
                        if roi_gradient.size > 0:
                            avg_gradient = np.mean(roi_gradient)
                            confidence = min(0.8, max(0.2, avg_gradient / 150))
                        else:
                            confidence = 0.2
                        
                        annotation = self._create_annotation(
                            center=(x, y),
                            bbox=(x1, y1, x2, y2),
                            confidence=confidence,
                            cup_type=CupType.TRANSPARENT,
                            method='gradient_boundary',
                            image=image,
                            radius=radius
                        )
                        
                        annotations.append(annotation)
        
        return annotations
    
    def _locate_cups_geometric(self, image: np.ndarray) -> List[CupAnnotation]:
        """基于几何特征的兜底检测"""
        annotations = []
        
        # 转换到HSV色彩空间
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # 定义茶杯相关的颜色范围
        color_masks = []
        
        # 白色/米色杯子
        white_mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 30, 255]))
        color_masks.append(white_mask)
        
        # 茶水颜色范围
        tea_mask = cv2.inRange(hsv, np.array([8, 30, 30]), np.array([25, 255, 200]))
        color_masks.append(tea_mask)
        
        # 合并所有颜色mask
        combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for mask in color_masks:
            combined_mask = cv2.bitwise_or(combined_mask, mask)
        
        # 形态学清理
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
        # 寻找轮廓
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if not (self.config['min_cup_area'] <= area <= self.config['max_cup_area']):
                continue
            
            # 几何特征验证
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = float(w) / h
            
            # 宽高比筛选（杯子接近正方形）
            if not (0.6 <= aspect_ratio <= 1.4):
                continue
            
            # 计算圆形度
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
                
            circularity = 4 * np.pi * area / (perimeter ** 2)
            if circularity < 0.3:
                continue
            
            # 计算实体度
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / hull_area if hull_area > 0 else 0
            
            if solidity >= 0.7:  # 足够实心
                center_x = x + w // 2
                center_y = y + h // 2
                
                confidence = min(0.7, (circularity + solidity) / 2.5)
                
                annotation = self._create_annotation(
                    center=(center_x, center_y),
                    bbox=(x, y, x + w, y + h),
                    confidence=confidence,
                    cup_type=CupType.UNKNOWN,
                    method='geometric',
                    image=image
                )
                
                annotations.append(annotation)
        
        return annotations
    
    def _create_annotation(self, center: Tuple[int, int], bbox: Tuple[int, int, int, int],
                          confidence: float, cup_type: CupType, method: str,
                          image: np.ndarray, radius: Optional[int] = None) -> CupAnnotation:
        """创建标准化的杯子标注"""
        
        annotation = CupAnnotation(
            center_point=center,
            bounding_box=bbox,
            confidence=confidence,
            cup_type=cup_type,
            detection_method=method,
            estimated_radius=radius
        )
        
        # 为透明杯子生成增强提示
        if cup_type == CupType.TRANSPARENT and self.config['generate_multi_points']:
            annotation = self._enhance_transparent_annotation(annotation, image)
        
        # 为所有杯子生成负样本点
        if self.config['generate_negative_points']:
            annotation.negative_points = self._generate_negative_points(annotation, image)
        
        # 检测杯口边缘
        if self.config['rim_detection']:
            annotation.rim_points = self._detect_rim_points(annotation, image)
        
        # 设置推荐的提示类型
        annotation.prompt_type = self._determine_prompt_type(annotation)
        
        return annotation
    
    def _enhance_transparent_annotation(self, annotation: CupAnnotation, image: np.ndarray) -> CupAnnotation:
        """为透明杯子生成多个提示点"""
        center_x, center_y = annotation.center_point
        radius = annotation.estimated_radius or 50
        
        # 生成圆周上的多个点
        angles = [0, 90, 180, 270]  # 四个方向
        prompt_points = [annotation.center_point]  # 包含中心点
        
        for angle in angles:
            rad = np.radians(angle)
            point_x = int(center_x + radius * 0.7 * np.cos(rad))
            point_y = int(center_y + radius * 0.7 * np.sin(rad))
            
            # 确保点在图像范围内
            point_x = max(0, min(image.shape[1] - 1, point_x))
            point_y = max(0, min(image.shape[0] - 1, point_y))
            
            prompt_points.append((point_x, point_y))
        
        annotation.prompt_points = prompt_points
        return annotation
    
    def _generate_negative_points(self, annotation: CupAnnotation, image: np.ndarray) -> List[Tuple[int, int]]:
        """生成负样本点（杯子外部的点）"""
        center_x, center_y = annotation.center_point
        x1, y1, x2, y2 = annotation.bounding_box
        
        # 在杯子边界框外生成负样本点
        negative_points = []
        
        # 边界框外的四个角落
        margin = 20
        candidates = [
            (x1 - margin, y1 - margin),  # 左上
            (x2 + margin, y1 - margin),  # 右上
            (x1 - margin, y2 + margin),  # 左下
            (x2 + margin, y2 + margin)   # 右下
        ]
        
        # 筛选有效的负样本点
        for x, y in candidates:
            if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                negative_points.append((x, y))
        
        return negative_points
    
    def _detect_rim_points(self, annotation: CupAnnotation, image: np.ndarray) -> List[Tuple[int, int]]:
        """检测杯口边缘点"""
        center_x, center_y = annotation.center_point
        x1, y1, x2, y2 = annotation.bounding_box
        
        # 提取ROI
        roi = image[y1:y2, x1:x2]
        if roi.size == 0:
            return []
        
        # 转换为灰度
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        
        # 检测边缘
        edges = cv2.Canny(gray_roi, 50, 150)
        
        # 寻找轮廓
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        rim_points = []
        if contours:
            # 选择最大的轮廓
            largest_contour = max(contours, key=cv2.contourArea)
            
            # 找到轮廓的最高点（杯口）
            if len(largest_contour) > 0:
                topmost = tuple(largest_contour[largest_contour[:, :, 1].argmin()][0])
                
                # 转换回原图坐标
                rim_x = topmost[0] + x1
                rim_y = topmost[1] + y1
                rim_points.append((rim_x, rim_y))
        
        return rim_points
    
    def _determine_prompt_type(self, annotation: CupAnnotation) -> PromptType:
        """确定推荐的SAM提示类型"""
        if annotation.cup_type == CupType.TRANSPARENT and annotation.prompt_points:
            return PromptType.MULTI_POINT
        elif annotation.confidence > 0.8:
            return PromptType.BOX
        else:
            return PromptType.POINT
    
    def _validate_transparent_features(self, image: np.ndarray, x: int, y: int, r: int) -> bool:
        """验证透明杯特征"""
        # 创建圆形mask
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (x, y), r, 255, -1)
        
        # 提取ROI
        roi = image[mask > 0]
        if len(roi) == 0:
            return False
        
        # 计算颜色方差（透明物体通常有较高的方差）
        color_variance = np.var(roi.reshape(-1, 3), axis=0).mean()
        
        # 计算边缘密度
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 30, 100)
        roi_edges = edges[mask > 0]
        edge_density = np.sum(roi_edges > 0) / len(roi_edges) if len(roi_edges) > 0 else 0
        
        # 透明杯的特征：高颜色方差 + 适中的边缘密度
        return color_variance > 150 and 0.1 < edge_density < 0.4
    
    def _post_process_annotations(self, annotations: List[CupAnnotation], image: np.ndarray) -> List[CupAnnotation]:
        """后处理：去重、优化"""
        if not annotations:
            return []
        
        # 按置信度排序
        annotations.sort(key=lambda x: x.confidence, reverse=True)
        
        # 非极大值抑制
        final_annotations = []
        
        for current in annotations:
            is_duplicate = False
            
            for existing in final_annotations:
                iou = self._calculate_iou(current.bounding_box, existing.bounding_box)
                
                if iou > self.config['nms_iou_threshold']:
                    is_duplicate = True
                    # 如果当前的更好，替换
                    if current.confidence > existing.confidence:
                        final_annotations.remove(existing)
                        final_annotations.append(current)
                    break
            
            if not is_duplicate:
                final_annotations.append(current)
        
        return final_annotations
    
    def _calculate_iou(self, box1: Tuple, box2: Tuple) -> float:
        """计算IoU"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # 计算交集
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    # === 外部接口方法 ===
    
    def get_sam_prompts(self, annotations: List[CupAnnotation]) -> List[Dict]:
        """生成SAM提示信息"""
        sam_prompts = []
        
        for i, annotation in enumerate(annotations):
            prompt = {
                'cup_id': i,
                'prompt_type': annotation.prompt_type.value,
                'center_point': annotation.center_point,
                'bounding_box': annotation.bounding_box,
                'confidence': annotation.confidence,
                'cup_type': annotation.cup_type.value
            }
            
            # 根据提示类型添加相应信息
            if annotation.prompt_type == PromptType.MULTI_POINT and annotation.prompt_points:
                prompt['point_coords'] = annotation.prompt_points
                prompt['point_labels'] = [1] * len(annotation.prompt_points)
            else:
                prompt['point_coords'] = [annotation.center_point]
                prompt['point_labels'] = [1]
            
            # 添加负样本点
            if annotation.negative_points:
                prompt['point_coords'].extend(annotation.negative_points)
                prompt['point_labels'].extend([0] * len(annotation.negative_points))
            
            sam_prompts.append(prompt)
        
        return sam_prompts
    
    def visualize(self, image: np.ndarray, annotations: List[CupAnnotation], 
                  save_path: Optional[str] = None) -> np.ndarray:
        """可视化检测结果"""
        vis_image = image.copy()
        
        colors = {
            CupType.OPAQUE: (0, 255, 0),        # 绿色
            CupType.TRANSPARENT: (255, 0, 0),   # 红色  
            CupType.UNKNOWN: (0, 0, 255)       # 蓝色
        }
        
        for i, annotation in enumerate(annotations):
            color = colors[annotation.cup_type]
            
            # 绘制边界框
            x1, y1, x2, y2 = annotation.bounding_box
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            
            # 绘制中心点
            cv2.circle(vis_image, annotation.center_point, 6, color, -1)
            
            # 绘制提示点
            if annotation.prompt_points:
                for point in annotation.prompt_points:
                    cv2.circle(vis_image, point, 4, (255, 255, 0), -1)
            
            # 绘制负样本点
            if annotation.negative_points:
                for point in annotation.negative_points:
                    cv2.circle(vis_image, point, 3, (128, 128, 128), -1)
            
            # 绘制杯口点
            if annotation.rim_points:
                for point in annotation.rim_points:
                    cv2.circle(vis_image, point, 3, (0, 255, 255), -1)
            
            # 添加标签
            label_text = f"{annotation.cup_type.value} {i+1}"
            cv2.putText(vis_image, label_text, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # 添加置信度
            conf_text = f"{annotation.confidence:.2f}"
            cv2.putText(vis_image, conf_text, (x1, y2+20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        if save_path:
            cv2.imwrite(save_path, cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
        
        return vis_image
    
    def save_annotations(self, annotations: List[CupAnnotation], file_path: str):
        """保存标注结果到文件"""
        data = {
            'cup_count': len(annotations),
            'annotations': [ann.to_dict() for ann in annotations],
            'config': self.config
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"标注结果已保存到: {file_path}")
    
    def load_annotations(self, file_path: str) -> List[CupAnnotation]:
        """从文件加载标注结果"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        annotations = [CupAnnotation.from_dict(ann_data) for ann_data in data['annotations']]
        self.logger.info(f"从 {file_path} 加载了 {len(annotations)} 个标注")
        
        return annotations


# ===== 工具函数 =====

def create_tea_config() -> Dict:
    """创建适合茶具场景的配置"""
    return {
        'enable_yolo': True,
        'enable_transparent_detection': False,  # 茶具主要是不透明的
        'enable_geometric_fallback': True,
        'confidence_threshold': 0.25,
        'min_cup_area': 600,
        'max_cup_area': 25000,
        'generate_multi_points': False,         # 不透明杯子不需要多点
        'generate_negative_points': True,       # 帮助SAM更准确
        'rim_detection': True
    }

def create_transparent_config() -> Dict:
    """创建适合透明杯场景的配置"""
    return {
        'enable_yolo': True,
        'enable_transparent_detection': True,   # 启用透明检测
        'enable_geometric_fallback': True,
        'confidence_threshold': 0.2,
        'generate_multi_points': True,          # 透明杯需要多点提示
        'generate_negative_points': True,
        'rim_detection': True,
        'edge_detection': {
            'canny_low': 20,
            'canny_high': 80,
            'hough_min_radius': 15,
            'hough_max_radius': 150,
            'hough_min_dist': 40
        }
    }


# ===== 使用示例 =====

def main(test_image_path=None):
    """使用示例和测试
    
    Args:
        test_image_path (str, optional): 测试图片的路径，如果不提供则使用DEFAULT_TEST_IMAGE常量中定义的路径
    """
    
    print("=== 杯子位置标注器测试 ===\n")
    
    # 示例1: 基础使用
    print("1. 基础使用示例")
    try:
        # 创建定位器
        locator = CupLocator()
        
        # 确定图像路径
        if test_image_path is None:
            test_image_path = DEFAULT_TEST_IMAGE
        
        print(f"使用测试图片: {test_image_path}")
        
        # 检查文件是否存在
        import os
        if not os.path.exists(test_image_path):
            print(f"警告: 图片文件 {test_image_path} 不存在，使用随机图像进行演示")
            # 使用随机图像做演示
            demo_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        else:
            # 加载真实图像
            demo_image = cv2.imread(test_image_path)
            if demo_image is None:
                print(f"警告: 无法加载图片 {test_image_path}，使用随机图像进行演示")
                demo_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            else:
                print(f"成功加载图片: {demo_image.shape}")
        
        # 定位杯子
        annotations = locator.locate_cups(demo_image)
        
        print(f"发现 {len(annotations)} 个杯子")
        for i, ann in enumerate(annotations):
            print(f"  杯子 {i+1}: {ann.cup_type.value}, 置信度 {ann.confidence:.3f}")
        
        # 生成SAM提示
        sam_prompts = locator.get_sam_prompts(annotations)
        print(f"生成了 {len(sam_prompts)} 个SAM提示")
        
    except Exception as e:
        print(f"基础测试出错: {e}")
    
    # 示例2: 茶具场景配置
    print("\n2. 茶具场景配置示例")
    try:
        tea_locator = CupLocator(create_tea_config())
        print("茶具专用定位器创建成功")
        
    except Exception as e:
        print(f"茶具配置测试出错: {e}")
    
    # 示例3: 透明杯场景配置
    print("\n3. 透明杯场景配置示例")
    try:
        transparent_locator = CupLocator(create_transparent_config())
        print("透明杯专用定位器创建成功")
        
    except Exception as e:
        print(f"透明杯配置测试出错: {e}")
    
    print("\n=== 测试完成 ===")


if __name__ == "__main__":
    import sys
    
    # 检查是否提供了命令行参数
    if len(sys.argv) > 1:
        test_image_path = sys.argv[1]
        print(f"使用命令行指定的图片路径: {test_image_path}")
        main(test_image_path)
    else:
        print("使用默认图片路径，或者可以通过命令行参数指定图片路径:")
        print("例如: python cup_locator.py your_image.jpg")
        main()