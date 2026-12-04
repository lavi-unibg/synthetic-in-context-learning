"""Render scenes with Blender."""
import argparse
import copy
import json
import math
import random
import os
import sys
from typing import Any, Dict, List, Mapping

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from render_objaverse import render_scene_3drf

INSIDE_BLENDER = True
try:
    import bpy
    from mathutils import Vector
except ImportError as e:
    print('WARNING: Not running inside Blender.', e)
    INSIDE_BLENDER = False

if INSIDE_BLENDER:
    try:
        import utils
    except ImportError as e:
        print('ERROR: Running render_images.py from Blender and cannot import utils.py.', e)
        sys.exit(1)

DIR = os.path.dirname(os.path.realpath(__file__))
directions = ['front', 'right', 'behind', 'left']

def parse_args(argv: str = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--objects', type=str, nargs='+', default=None,
                        help='List of object names to render.')
    parser.add_argument('--render-random', action='store_true', default=False,
                        help='Render scenes with random rotations and positions.')
    parser.add_argument('--max-images', type=int, default=1, 
                        help='Maximum number of images to render per pair.')
    parser.add_argument('--distance-between-objects', type=float, default=3, 
                        help='Distance between object centers in meters.')
    parser.add_argument('--object1-rotation', type=float, default=0)
    parser.add_argument('--object2-rotation', type=float, default=0)
    parser.add_argument('--direction', default='front', choices=['left', 'right', 'behind', 'front'])
    
    parser.add_argument('--max-camera-configs', type=int, default=1)
    parser.add_argument('--camera-tilt', type=float, default=None)
    parser.add_argument('--camera-pan', type=float, default=None)
    parser.add_argument('--camera-height', type=float, default=None)
    parser.add_argument('--camera-focal-length', type=float, default=None)
    parser.add_argument('--filename-prefix', type=str, default='test_render')
    return parser.parse_args(argv)

def generate_camera_configs(max_configs: int) -> List[Dict[str, Any]]:
    camera_configs = []
    for tilt in [85, 90, 95]:
        for pan in [40, 45, 50]:
            for height in [0.5, 1, 1.5]:
                for focal_length in [50, 60, 70]:
                    camera_configs.append({
                        'tilt': tilt,
                        'pan': pan,
                        'height': height,
                        'focal_length': focal_length
                    })
    random.seed(42)
    random.shuffle(camera_configs)
    return camera_configs[:max_configs]

def candidate_objects_with_rotations(obj: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    default_orientation = obj['default_orientation']
    if default_orientation:
        ret_objs = []
        for i, rotate_direction in enumerate([0, math.pi / 2, math.pi, 3 * math.pi / 2]):
            ret_obj = copy.deepcopy(obj)
            ret_obj['rotation'] = rotate_direction
            ret_obj['orientation'] = directions[(directions.index(default_orientation) + i) % 4]
            ret_objs.append(ret_obj)
        return ret_objs
    else:
        ret_obj = copy.deepcopy(obj)
        ret_obj['rotation'] = 0
        ret_obj['orientation'] = None
        return [ret_obj]

def render_random_scenes(args: argparse.Namespace, 
                        obj_names: List[str], 
                        properties: Mapping[str, Any], 
                        camera_configs: List[Dict[str, Any]], 
                        config: Dict[str, Any], 
                        max_images: int, 
                        prefix: str) -> None:
    
    # 1. Generate all possible candidates
    all_candidates = []
    for i, obj_i in enumerate(obj_names):
        for j, obj_j in enumerate(obj_names):
            if i < j:
                obj_i_with_rotation = candidate_objects_with_rotations(properties[obj_i])
                obj_j_with_rotation = candidate_objects_with_rotations(properties[obj_j]) 
                
                for direction in directions:
                    for obj_i_r in obj_i_with_rotation:
                        for obj_j_r in obj_j_with_rotation:
                            for camera_config in camera_configs:
                                all_candidates.append((obj_i, obj_j, obj_i_r, obj_j_r, direction, camera_config))

    # 2. Randomly shuffle the compositions
    random.shuffle(all_candidates)

    image_count = 0

    # 3. Loop over the random compositions
    for obj_i, obj_j, obj_i_r, obj_j_r, direction, camera_config in all_candidates:
        # If we have reached the quota of required valid images, exit
        if image_count >= max_images:
            break

        overall_combination_prefix = f"{obj_i}_{obj_j}"
        
        os.makedirs(config['output_image_dir'], exist_ok=True)
        os.makedirs(config['output_scene_dir'], exist_ok=True)
        
        # Generate the path with the current index
        img_path = os.path.join(config['output_image_dir'], (prefix + overall_combination_prefix + "_" + '%06d.png') % image_count)
        scene_path = os.path.join(config['output_scene_dir'], (prefix + overall_combination_prefix + "_" + '%06d.json') % image_count)
        
        if all([args.camera_tilt, args.camera_pan, args.camera_height, args.camera_focal_length]):
            camera_settings = {
                'tilt': args.camera_tilt,
                'pan': args.camera_pan,
                'height': args.camera_height,
                'focal_length': args.camera_focal_length
            }
        else:
            camera_settings = camera_config
        
        # 4. Perform rendering and check validity
        is_valid = render_scene_3drf(
            args, config, camera_settings, properties, 
            image_count, img_path, scene_path, (obj_i_r, obj_j_r), direction
        )
        
        # 5. If the composition is valid, count and advance; otherwise discard and move to the next one
        if is_valid:
            image_count += 1
        else:
            # Remove empty/partial files if created before discarding (optional)
            if os.path.exists(img_path):
                os.remove(img_path)
            if os.path.exists(scene_path):
                os.remove(scene_path)

def main(args: argparse.Namespace) -> None:
    with open(os.path.join(DIR, 'config.json'), 'r') as file:
        config = json.load(file)
        
    config['properties_json'] = os.path.join(DIR, config['properties_json'])
    config['base_scene_blendfile'] = os.path.join(DIR, config['base_scene_blendfile'])
    config['shape_dir'] = os.path.join(DIR, config['shape_dir'])
    config['material_dir'] = os.path.join(DIR, config['material_dir'])
    config['output_image_dir'] = os.path.join(DIR, config['output_image_dir'])
    config['output_scene_dir'] = os.path.join(DIR, config['output_scene_dir'])
    
    os.makedirs(config['output_image_dir'], exist_ok=True)
    os.makedirs(config['output_scene_dir'], exist_ok=True)

    prefix = args.filename_prefix.replace('-', '_') + '_'

    with open(config['properties_json'], 'r') as f:
        properties = json.load(f)

    obj_names = sorted(properties.keys()) if args.objects is None else args.objects

    if args.render_random:
        camera_configs = generate_camera_configs(args.max_camera_configs)
        render_random_scenes(args, obj_names, properties, camera_configs, config, args.max_images, prefix)
    else:
        img_path = os.path.join(config['output_image_dir'], prefix + '.png')
        scene_path = os.path.join(config['output_scene_dir'], prefix + '.json')
        assert len(obj_names) == 2
        
        ground_name, figure_name = obj_names
        ground = properties[ground_name]
        figure = properties[figure_name]
        
        ground['rotation'] = math.radians(args.object1_rotation if args.object1_rotation is not None else 0)
        figure['rotation'] = math.radians(args.object2_rotation if args.object2_rotation is not None else 0)
        
        if ground['default_orientation']:
            ground['orientation'] = directions[(directions.index(properties[ground_name]['default_orientation']) + round(args.object1_rotation / 90)) % 4]
        else:
            ground['orientation'] = None
            
        if figure['default_orientation']:
            figure['orientation'] = directions[(directions.index(properties[figure_name]['default_orientation']) + round(args.object2_rotation / 90)) % 4]
        else:
            figure['orientation'] = None

       # Valori di fallback predefiniti se i parametri fotocamera sono None
        camera_settings = {
            'tilt': args.camera_tilt if args.camera_tilt is not None else 85.0,
            'pan': args.camera_pan if args.camera_pan is not None else 45.0,
            'height': args.camera_height if args.camera_height is not None else 1.0,
            'focal_length': args.camera_focal_length if args.camera_focal_length is not None else 50.0
        }
        render_scene_3drf(args, config, camera_settings, properties, 0, img_path, scene_path, (ground, figure), args.direction)

if __name__ == '__main__':
    if INSIDE_BLENDER:
        argv = utils.extract_args()
        args = parse_args(argv)
        main(args)
    elif '--help' in sys.argv or '-h' in sys.argv:
        parse_args('--help')
    else:
        print("Esegui lo script direttamente tramite Blender:\n  blender --background --python render_images.py -- [args]")