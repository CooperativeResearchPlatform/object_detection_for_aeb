#include "perception/centerpoint_postprocessor.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

using perception::CenterPointPostprocessor;
using perception::centerPointNuscenesPostprocessConfig;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL line %d: %s\n", __LINE__, #cond); ++failures; } } while (0)
#define NEAR(a, b) CHECK(std::fabs((a) - (b)) < 1e-3F)

struct Tensors
{
    std::size_t cells;
    std::vector<float> cls, bbox, rot;
    explicit Tensors(const CenterPointPostprocessor & pp)
    : cells(pp.config().grid_height * pp.config().grid_width),
      cls(pp.clsChannels() * cells, -10.0F),
      bbox(pp.bboxChannels() * cells, 0.0F),
      rot(pp.rotChannels() * cells, 0.0F) {}

    void put(std::size_t task, std::size_t cls_channel, std::size_t iy, std::size_t ix, float logit,
             float reg_x, float reg_y, float z, float d0, float d1, float d2,
             float vx, float vy, float sin_v, float cos_v, std::size_t w)
    {
        const std::size_t cell = iy * w + ix;
        cls[cls_channel * cells + cell] = logit;
        const float v[8] = {reg_x, reg_y, z, std::log(d0), std::log(d1), std::log(d2), vx, vy};
        for (std::size_t i = 0; i < 8; ++i) bbox[(task * 8 + i) * cells + cell] = v[i];
        rot[(task * 2) * cells + cell] = sin_v;
        rot[(task * 2 + 1) * cells + cell] = cos_v;
    }
};

int main()
{
    const CenterPointPostprocessor pp(centerPointNuscenesPostprocessConfig());
    const std::size_t w = pp.config().grid_width;

    CHECK(pp.clsChannels() == 10 && pp.bboxChannels() == 48 && pp.rotChannels() == 12);

    // --- one car + a weaker neighbour (must be suppressed) + two pedestrians (kept) ---
    {
        Tensors t(pp);
        t.put(0, 0, 64, 70, 3.0F, 0.25F, 0.5F, 1.0F, 4.5F, 2.0F, 1.6F, 1.0F, -2.0F, 1.0F, 0.0F, w);
        t.put(0, 0, 64, 71, 2.5F, 0.0F, 0.0F, 1.0F, 4.5F, 2.0F, 1.6F, 0.0F, 0.0F, 1.0F, 0.0F, w);
        t.put(5, 8, 30, 30, 2.0F, 0.0F, 0.0F, 0.9F, 0.6F, 0.6F, 1.7F, 0.0F, 0.0F, 0.0F, 1.0F, w);
        t.put(5, 8, 30, 31, 1.0F, 0.0F, 0.0F, 0.9F, 0.6F, 0.6F, 1.7F, 0.0F, 0.0F, 0.0F, 1.0F, w);

        const auto dets = pp.decode(t.cls.data(), t.cls.size(), t.bbox.data(), t.bbox.size(),
                                    t.rot.data(), t.rot.size());
        CHECK(dets.size() == 3);
        if (dets.size() == 3) {
            // sorted by score: car (sigmoid(3)), pedestrian (sigmoid(2)), pedestrian (sigmoid(1))
            NEAR(dets[0].score, 1.0F / (1.0F + std::exp(-3.0F)));
            CHECK(dets[0].class_id == 0);
            NEAR(dets[0].x, (70 + 0.25F) * 0.8F - 51.2F);   // 5.0
            NEAR(dets[0].y, (64 + 0.5F) * 0.8F - 51.2F);    // 0.4
            NEAR(dets[0].z, 1.0F);
            NEAR(dets[0].length, 4.5F);
            NEAR(dets[0].width, 2.0F);
            NEAR(dets[0].height, 1.6F);
            NEAR(dets[0].yaw, 1.5707963F);
            NEAR(dets[0].vx, 1.0F);
            NEAR(dets[0].vy, -2.0F);
            CHECK(dets[1].class_id == 8 && dets[2].class_id == 8);
            NEAR(dets[1].yaw, 0.0F);
        }
    }

    // --- score threshold: logit just below logit(0.1) is rejected ---
    {
        Tensors t(pp);
        t.put(0, 0, 10, 10, std::log(0.1F / 0.9F) - 0.01F, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, w);
        CHECK(pp.decode(t.cls.data(), t.cls.size(), t.bbox.data(), t.bbox.size(),
                        t.rot.data(), t.rot.size()).empty());
    }

    // --- top-K / max detections ---
    {
        Tensors t(pp);
        for (std::size_t i = 0; i < 100; ++i) {   // 100 pedestrians, 20 cells apart (> any NMS radius)
            t.put(5, 8, (i / 10) * 12, (i % 10) * 12, 2.0F + 0.001F * i, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, w);
        }
        auto cfg = centerPointNuscenesPostprocessConfig();
        cfg.max_detections_per_task = 83;
        const CenterPointPostprocessor limited(cfg);
        const auto dets = limited.decode(t.cls.data(), t.cls.size(), t.bbox.data(), t.bbox.size(),
                                         t.rot.data(), t.rot.size());
        CHECK(dets.size() == 83);
    }

    // --- non-finite values are skipped, center range is enforced ---
    {
        Tensors t(pp);
        t.put(0, 0, 20, 20, 3.0F, std::nanf(""), 0, 0, 1, 1, 1, 0, 0, 0, 1, w);   // NaN reg -> skipped
        t.put(0, 0, 100, 100, 3.0F, 0, 0, 50.0F, 1, 1, 1, 0, 0, 0, 1, w);          // z = 50 -> outside range
        CHECK(pp.decode(t.cls.data(), t.cls.size(), t.bbox.data(), t.bbox.size(),
                        t.rot.data(), t.rot.size()).empty());
    }

    // --- invalid inputs ---
    {
        Tensors t(pp);
        bool threw = false;
        try { pp.decode(t.cls.data(), t.cls.size() - 1, t.bbox.data(), t.bbox.size(), t.rot.data(), t.rot.size()); }
        catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);

        threw = false;
        try { pp.decode(nullptr, 0, t.bbox.data(), t.bbox.size(), t.rot.data(), t.rot.size()); }
        catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);

        threw = false;
        try { auto c = centerPointNuscenesPostprocessConfig(); c.class_names.pop_back(); CenterPointPostprocessor bad(c); }
        catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);
    }

    std::printf(failures == 0 ? "ALL TESTS PASSED\n" : "%d FAILURE(S)\n", failures);
    return failures == 0 ? 0 : 1;
}
