"""Render scenes with Blender without diffusion dependency."""
import argparse
import math
import os
import json
import numpy as np
from typing import Any, Dict, List
import bpy
import bpy_extras
from mathutils import Vector

def check_overlap(obj1: bpy.types.Object, obj2: bpy.types.Object, camera: bpy.types.Object, width: int, height: int, direction: str) -> bool:
    """Determine if two objects overlap in the rendered image."""
    bboxes = []
    obj_areas = []
    for obj in [obj1, obj2]:
        coords_2d = [
            bpy_extras.object_utils.world_to_camera_view(bpy.context.scene, camera, obj.matrix_world @ Vector(corner))
            for corner in obj.bound_box
        ]
        us = [co.x for co in coords_2d]
        vs = [co.y for co in coords_2d]
        x_min, x_max = min(us) * width, max(us) * width
        y_min, y_max = min(vs) * height, max(vs) * height
        area = max(0, x_max - x_min) * max(0, y_max - y_min)
        bboxes.append((x_min, x_max, y_min, y_max, area))
        obj_areas.append(area)

    x_min1, x_max1, y_min1, y_max1, _ = bboxes[0]
    x_min2, x_max2, y_min2, y_max2, _ = bboxes[1]
    inter_x = max(0, min(x_max1, x_max2) - max(x_min1, x_min2))
    inter_y = max(0, min(y_max1, y_max2) - max(y_min1, y_min2))
    intersection_area = inter_x * inter_y

    if direction in ['left', 'right']:
        return intersection_area > 0
    if intersection_area >= 0.75 * min(obj_areas):
        return (obj_areas[0] < obj_areas[1] and direction == 'front') or (obj_areas[0] >= obj_areas[1] and direction == 'behind')
    return False

def add_objects_3drf(objects: List[Dict[str, Any]], config: Dict[str, Any], properties: Dict[str, Any]) -> None:
    """Add objects to the current Blender scene."""
    assert len(objects) == 2
    scale_factor = 1.0
    
    g0 = properties[objects[0]['name']]['group']
    g1 = properties[objects[1]['name']]['group']
    if g0 == 'small':
        scale_factor = 3.0 if g1 == 'small' else 1.8
    elif g0 == 'medium':
        scale_factor = 1.8 if g1 == 'small' else 1.3

    for obj in objects:
        object_name = obj['name']
        object_dir = os.path.join(config['shape_dir'], properties[object_name]['file'])
        
        bpy.ops.wm.append(directory=os.path.join(object_dir, 'Object'), filename=object_name)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        bpy.ops.object.origin_set(type='ORIGIN_CENTER_OF_MASS', center='BOUNDS')
        
        selected_obj = bpy.data.objects[object_name]
        bpy.ops.object.select_all(action='DESELECT')
        selected_obj.select_set(True)
        bpy.context.view_layer.objects.active = selected_obj
        
        selected_obj.location = (0, 0, 0)
        scale = obj['scale'] * scale_factor
        bpy.ops.transform.resize(value=(scale, scale, scale))
        
        x, y = obj['position']
        bbox = [selected_obj.matrix_world @ Vector(corner) for corner in selected_obj.bound_box]
        min_z = min(v.z for v in bbox)
        bpy.ops.transform.translate(value=(x, y, -min_z))
        
        selected_obj.rotation_mode = 'XYZ'
        selected_obj.rotation_euler = [0, 0, obj['rotation']]
        bpy.ops.object.select_all(action='DESELECT')

def render_scene_3drf(args: argparse.Namespace,
                    config: Dict[str, Any],
                    camera_settings: Dict[str, Any],
                    properties: Dict[str, Any],
                    index: int,
                    output_image: str,
                    output_scene: str,
                    objects: List[Dict[str, Any]],
                    direction: str) -> bool:
    """Render a scene and save scene metadata to JSON. True is returned if the scene is valid (no overlap), False otherwise."""
    intrinsic_directions = config['intrinsic_directions']
    caption_templates = config['caption_templates']
    
    bpy.ops.wm.open_mainfile(filepath=config['base_scene_blendfile'])
    
    render_args = bpy.context.scene.render
    render_args.engine = 'CYCLES'
    render_args.filepath = output_image
    render_args.resolution_x = config['width']
    render_args.resolution_y = config['height']
    render_args.resolution_percentage = 100
    # Gestione dimensione tile compatibile con tutte le versioni di Blender
    if hasattr(bpy.context.scene.cycles, 'tile_size'):
        bpy.context.scene.cycles.tile_size = config.get('render_tile_size', 256)
    elif hasattr(bpy.context.scene.cycles, 'tile_x'):
        bpy.context.scene.cycles.tile_x = config.get('render_tile_size', 256)
        bpy.context.scene.cycles.tile_y = config.get('render_tile_size', 256)
    if config['use_gpu']:
        bpy.context.scene.cycles.device = 'GPU'

    scene_struct = {
        'image_index': index,
        'image_filename': os.path.basename(output_image)
    }
    
    ground, figure = objects
    
    bpy.ops.mesh.primitive_plane_add(size=5)
    plane = bpy.context.object
    
    camera = bpy.data.objects['Camera']
    camera.rotation_euler = (math.radians(camera_settings['tilt']), 0, math.radians(camera_settings['pan']))
    camera.location[2] = camera_settings['height']
    camera.data.lens = camera_settings['focal_length']
    scene_struct['camera'] = camera_settings

    plane_normal = plane.data.vertices[0].normal
    cam_behind = camera.matrix_world.to_quaternion() @ Vector((0, 0, -1))
    cam_left = camera.matrix_world.to_quaternion() @ Vector((-1, 0, 0))
    plane_behind = (cam_behind - cam_behind.project(plane_normal)).normalized()
    plane_left = (cam_left - cam_left.project(plane_normal)).normalized()
    
    bpy.ops.object.delete()

    scene_directions = {
        'behind': tuple(plane_behind),
        'front': tuple(-plane_behind),
        'left': tuple(plane_left),
        'right': tuple(-plane_left),
    }

    direction_vector = np.array(scene_directions[direction])[:2]
    normalized_direction = direction_vector / np.linalg.norm(direction_vector)
    ground['position'] = (-normalized_direction * (args.distance_between_objects / 2)).tolist()
    figure['position'] = (normalized_direction * (args.distance_between_objects / 2)).tolist()
    
    add_objects_3drf(objects, config, properties)

    bpy.context.scene.world.use_nodes = True
    bg_node = bpy.context.scene.world.node_tree.nodes['Background']
    bg_node.inputs['Color'].default_value = (0.5, 0.5, 0.5, 1)

    while True:
        try:
            bpy.ops.render.render(write_still=True)
            break
        except Exception as e:
            print("Render error:", e)

    if check_overlap(bpy.data.objects[ground['name']], bpy.data.objects[figure['name']], camera, config['width'], config['height'], direction):
        print('\nOverlap detected, skipping...\n')
        if os.path.exists(output_image):
            os.remove(output_image)
        return False

    # Salva le metainformazioni della scena
    scene_struct['ground_object'] = {
        'name': ground['name'],
        'orientation': ground['orientation'],
        'rotation': ground['rotation'],
        'position': ground['position']
    }
    scene_struct['figure_object'] = {
        'name': figure['name'],
        'orientation': figure['orientation'],
        'rotation': figure['rotation'],
        'position': figure['position']
    }

    reversed_direction = {'behind': 'front', 'front': 'behind', 'left': 'right', 'right': 'left'}
    scene_struct['translational_relation_caption'] = caption_templates['3d_translation'][direction].format(figure['name'], ground['name'])
    scene_struct['reflectional_relation_caption'] = caption_templates['3d_reflection'][direction].format(figure['name'], ground['name'])
    
    if ground['orientation']:
        scene_struct['ground_object']['intrinsic_relation'] = intrinsic_directions[ground['orientation']][direction]
        scene_struct['ground_object']['intrinsic_caption'] = caption_templates['3d_intrinsic'][scene_struct['ground_object']['intrinsic_relation']].format(ground['name'], figure['name'])
    if figure['orientation']:
        scene_struct['figure_object']['intrinsic_relation'] = intrinsic_directions[figure['orientation']][reversed_direction[direction]]
        scene_struct['figure_object']['intrinsic_caption'] = caption_templates['3d_intrinsic'][scene_struct['figure_object']['intrinsic_relation']].format(figure['name'], ground['name'])

    with open(output_scene, 'w') as f:
        json.dump(scene_struct, f, indent=2)

    return True