#ifndef PERCEPTION_CENTERPOINT_POSTPROCESSOR_HPP_
#define PERCEPTION_CENTERPOINT_POSTPROCESSOR_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace perception
{

// One decoded 3D detection, in the LiDAR frame of the input point cloud.
//
// NOTE: the conventions below follow the MMDetection3D nuScenes CenterPoint
// head. They are NOT yet verified against reference output of the deployed
// model (see "Open points" in the accompanying notes):
//  - z is the box centre height (gravity centre), not the bottom face.
//  - dim head order is (length, width, height): channel 0 is the long side, along yaw
//    (checked on Lexus data: cars come out as ~4.4 x 1.9 x 1.7).
//  - yaw is atan2(sin, cos) of the `rot` head, unconverted [rad].
struct Detection
{
    float x{};
    float y{};
    float z{};
    float length{};   // box extent along the heading (yaw) direction = dim head channel 0
    float width{};    // box extent across the heading = dim head channel 1
    float height{};
    float yaw{};
    float vx{};
    float vy{};
    float score{};
    std::int32_t class_id{};  // index into CenterPointPostprocessConfig::class_names
};

struct CenterPointPostprocessConfig
{
    // BEV output grid of the network: [H, W] (y rows, x columns).
    std::size_t grid_height{128};
    std::size_t grid_width{128};

    // Voxel grid origin and size of the preprocessor (x, y only).
    std::array<float, 2> min_xy{-51.2F, -51.2F};
    std::array<float, 2> voxel_size_xy{0.2F, 0.2F};
    std::int32_t out_size_factor{4};

    // Number of classes of each task head, in channel order.
    std::vector<std::int32_t> task_class_counts{1, 2, 2, 1, 2, 2};
    std::vector<std::string> class_names{
        "car", "truck", "construction_vehicle", "bus", "trailer",
        "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"};

    // Per task: centres closer than this (compared with the SQUARED distance,
    // as in mmdet3d's circle_nms) suppress the lower scoring one.
    std::vector<float> circle_nms_min_radius{4.0F, 12.0F, 10.0F, 1.0F, 0.85F, 0.175F};

    float score_threshold{0.1F};                  // on sigmoid(score), [0, 1)
    std::size_t max_candidates_per_task{500};     // top-K before NMS
    std::size_t max_detections_per_task{83};      // after NMS

    // Boxes whose centre is outside [min_x, min_y, min_z, max_x, max_y, max_z] are dropped.
    std::array<float, 6> post_center_range{-61.2F, -61.2F, -10.0F, 61.2F, 61.2F, 10.0F};
};

// Standard nuScenes CenterPoint-pillar values (see defaults above).
CenterPointPostprocessConfig centerPointNuscenesPostprocessConfig();

class CenterPointPostprocessor
{
public:
    // Head layout, fixed by the exported ONNX graph:
    //   cls_score0    [1, sum(task_class_counts), H, W]  heatmap logits (no sigmoid in graph)
    //   bbox_pred0    [1, 8 * tasks, H, W]  per task: reg(2) height(1) dim(3, log) vel(2)
    //   dir_cls_pred0 [1, 2 * tasks, H, W]  per task: rot sin, cos
    static constexpr std::size_t kBoxChannelsPerTask = 8;
    static constexpr std::size_t kRotChannelsPerTask = 2;

    explicit CenterPointPostprocessor(CenterPointPostprocessConfig config);

    std::size_t clsChannels() const { return total_classes_; }
    std::size_t bboxChannels() const { return kBoxChannelsPerTask * config_.task_class_counts.size(); }
    std::size_t rotChannels() const { return kRotChannelsPerTask * config_.task_class_counts.size(); }
    const CenterPointPostprocessConfig & config() const { return config_; }

    // The *_size arguments are element counts of the (batch 1) tensors.
    // Throws std::invalid_argument on null pointers or size mismatch.
    std::vector<Detection> decode(
        const float * cls_score, std::size_t cls_score_size,
        const float * bbox_pred, std::size_t bbox_pred_size,
        const float * dir_cls_pred, std::size_t dir_cls_pred_size) const;

private:
    CenterPointPostprocessConfig config_;
    std::size_t total_classes_{0};
};

}  // namespace perception

#endif  // PERCEPTION_CENTERPOINT_POSTPROCESSOR_HPP_
