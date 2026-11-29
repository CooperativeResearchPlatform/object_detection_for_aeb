#include "perception/centerpoint_postprocessor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace perception
{

namespace
{

struct Candidate
{
    float logit;
    std::size_t cls;   // global class channel
    std::size_t cell;  // iy * W + ix
};

bool betterCandidate(const Candidate & a, const Candidate & b)
{
    if (a.logit != b.logit) {
        return a.logit > b.logit;
    }
    // Deterministic tie-break.
    if (a.cell != b.cell) {
        return a.cell < b.cell;
    }
    return a.cls < b.cls;
}

float sigmoid(float value)
{
    return 1.0F / (1.0F + std::exp(-value));
}

}  // namespace

CenterPointPostprocessConfig centerPointNuscenesPostprocessConfig()
{
    return CenterPointPostprocessConfig{};
}

CenterPointPostprocessor::CenterPointPostprocessor(CenterPointPostprocessConfig config)
: config_(std::move(config))
{
    if (config_.grid_height == 0 || config_.grid_width == 0) {
        throw std::invalid_argument("grid size must be positive");
    }
    if (config_.out_size_factor <= 0) {
        throw std::invalid_argument("out_size_factor must be positive");
    }
    for (std::size_t axis = 0; axis < 2; ++axis) {
        if (!std::isfinite(config_.min_xy[axis]) ||
            !std::isfinite(config_.voxel_size_xy[axis]) ||
            config_.voxel_size_xy[axis] <= 0.0F)
        {
            throw std::invalid_argument("min_xy / voxel_size_xy must be finite, voxel size > 0");
        }
    }
    if (config_.task_class_counts.empty()) {
        throw std::invalid_argument("task_class_counts must not be empty");
    }
    for (const std::int32_t count : config_.task_class_counts) {
        if (count <= 0) {
            throw std::invalid_argument("every task must have at least one class");
        }
        total_classes_ += static_cast<std::size_t>(count);
    }
    if (config_.class_names.size() != total_classes_) {
        throw std::invalid_argument("class_names size must equal the total class count");
    }
    if (config_.circle_nms_min_radius.size() != config_.task_class_counts.size()) {
        throw std::invalid_argument("circle_nms_min_radius needs one value per task");
    }
    for (const float radius : config_.circle_nms_min_radius) {
        if (!std::isfinite(radius) || radius < 0.0F) {
            throw std::invalid_argument("circle_nms_min_radius must be finite and >= 0");
        }
    }
    if (!(config_.score_threshold >= 0.0F && config_.score_threshold < 1.0F)) {
        throw std::invalid_argument("score_threshold must be in [0, 1)");
    }
    if (config_.max_candidates_per_task == 0 || config_.max_detections_per_task == 0) {
        throw std::invalid_argument("max_candidates_per_task / max_detections_per_task must be > 0");
    }
}

std::vector<Detection> CenterPointPostprocessor::decode(
    const float * cls_score, std::size_t cls_score_size,
    const float * bbox_pred, std::size_t bbox_pred_size,
    const float * dir_cls_pred, std::size_t dir_cls_pred_size) const
{
    const std::size_t cells = config_.grid_height * config_.grid_width;
    const std::size_t num_tasks = config_.task_class_counts.size();

    if (cls_score == nullptr || bbox_pred == nullptr || dir_cls_pred == nullptr) {
        throw std::invalid_argument("output tensor pointer is null");
    }
    if (cls_score_size != clsChannels() * cells ||
        bbox_pred_size != bboxChannels() * cells ||
        dir_cls_pred_size != rotChannels() * cells)
    {
        throw std::invalid_argument("output tensor size does not match the configured head layout");
    }

    // sigmoid(v) > t  <=>  v > logit(t); avoids exp() for the (many) rejected cells.
    const float threshold = config_.score_threshold;
    const float logit_threshold = threshold <= 0.0F
        ? -std::numeric_limits<float>::infinity()
        : std::log(threshold / (1.0F - threshold));

    const float stride_x = static_cast<float>(config_.out_size_factor) * config_.voxel_size_xy[0];
    const float stride_y = static_cast<float>(config_.out_size_factor) * config_.voxel_size_xy[1];
    const auto & range = config_.post_center_range;

    std::vector<Detection> result;
    std::size_t class_offset = 0;

    for (std::size_t task = 0; task < num_tasks; ++task) {
        const std::size_t task_classes = static_cast<std::size_t>(config_.task_class_counts[task]);

        // 1) Candidates above the score threshold, then top-K.
        std::vector<Candidate> candidates;
        for (std::size_t c = class_offset; c < class_offset + task_classes; ++c) {
            const float * channel = cls_score + c * cells;
            for (std::size_t cell = 0; cell < cells; ++cell) {
                const float logit = channel[cell];
                if (std::isfinite(logit) && logit > logit_threshold) {
                    candidates.push_back({logit, c, cell});
                }
            }
        }
        if (candidates.size() > config_.max_candidates_per_task) {
            std::nth_element(
                candidates.begin(),
                candidates.begin() + static_cast<std::ptrdiff_t>(config_.max_candidates_per_task),
                candidates.end(), betterCandidate);
            candidates.resize(config_.max_candidates_per_task);
        }
        std::sort(candidates.begin(), candidates.end(), betterCandidate);

        // 2) Decode boxes (best first) and run circle NMS on the fly.
        const std::size_t box_base = task * kBoxChannelsPerTask;
        const std::size_t rot_base = task * kRotChannelsPerTask;
        const float suppress_dist_sq = config_.circle_nms_min_radius[task];
        const std::size_t first_of_task = result.size();

        for (const Candidate & candidate : candidates) {
            if (result.size() - first_of_task >= config_.max_detections_per_task) {
                break;
            }
            const std::size_t cell = candidate.cell;
            const auto at = [&](const float * tensor, std::size_t channel) {
                return tensor[channel * cells + cell];
            };

            const float reg_x = at(bbox_pred, box_base + 0);
            const float reg_y = at(bbox_pred, box_base + 1);
            const float height_z = at(bbox_pred, box_base + 2);
            const float dim_0 = std::exp(at(bbox_pred, box_base + 3));
            const float dim_1 = std::exp(at(bbox_pred, box_base + 4));
            const float dim_2 = std::exp(at(bbox_pred, box_base + 5));
            const float vel_x = at(bbox_pred, box_base + 6);
            const float vel_y = at(bbox_pred, box_base + 7);
            const float rot_sin = at(dir_cls_pred, rot_base + 0);
            const float rot_cos = at(dir_cls_pred, rot_base + 1);

            const float values[] = {reg_x, reg_y, height_z, dim_0, dim_1, dim_2,
                                    vel_x, vel_y, rot_sin, rot_cos};
            if (!std::all_of(std::begin(values), std::end(values),
                             [](float v) { return std::isfinite(v); }))
            {
                continue;
            }

            const std::size_t iy = cell / config_.grid_width;
            const std::size_t ix = cell % config_.grid_width;

            Detection det;
            det.x = (static_cast<float>(ix) + reg_x) * stride_x + config_.min_xy[0];
            det.y = (static_cast<float>(iy) + reg_y) * stride_y + config_.min_xy[1];
            det.z = height_z;

            if (det.x < range[0] || det.y < range[1] || det.z < range[2] ||
                det.x > range[3] || det.y > range[4] || det.z > range[5])
            {
                continue;
            }

            bool suppressed = false;
            for (std::size_t k = first_of_task; k < result.size(); ++k) {
                const float dx = result[k].x - det.x;
                const float dy = result[k].y - det.y;
                if (dx * dx + dy * dy <= suppress_dist_sq) {
                    suppressed = true;
                    break;
                }
            }
            if (suppressed) {
                continue;
            }

            det.length = dim_0;
            det.width = dim_1;
            det.height = dim_2;
            det.yaw = std::atan2(rot_sin, rot_cos);
            det.vx = vel_x;
            det.vy = vel_y;
            det.score = sigmoid(candidate.logit);
            det.class_id = static_cast<std::int32_t>(candidate.cls);
            result.push_back(det);
        }

        class_offset += task_classes;
    }

    std::stable_sort(
        result.begin(), result.end(),
        [](const Detection & a, const Detection & b) { return a.score > b.score; });
    return result;
}

}  // namespace perception
