#ifndef MOTO_UTILS_CODEGEN_HPP
#define MOTO_UTILS_CODEGEN_HPP

#include <moto/core/fields.hpp> // Assuming moto::field_t is defined here
#include <moto/ocp/sym.hpp>

#include <mutex>

// 3rd-party includes
#include "nlohmann/json.hpp" // nlohmann/json
#include <casadi/casadi.hpp>
#include <re2/re2.h>

#include <moto/core/sparse.hpp> // moto::sparsity

namespace moto {
namespace utils {

// Namespace aliases
namespace fs = std::filesystem;
using json = nlohmann::json;

std::string compute_md5(const std::string &file_path);
std::string compute_md5_from_bytes(std::string_view content);

namespace cs_codegen {

cs::SX tangent_map(const sym &input);
cs::SX tangent_jacobian(const cs::SX &output, const sym &input);

struct job_list {
    using job_type = std::function<void()>;
    std::vector<job_type> jobs;
    void wait_until_finished();
    auto &add(job_type &&w) {
        jobs.emplace_back(std::move(w));
        return *this;
    }
    auto &add(job_list &&other) {
        jobs.insert(jobs.end(), std::make_move_iterator(other.jobs.begin()), std::make_move_iterator(other.jobs.end()));
        return *this;
    }
    /// @brief add a callback to be executed after each job
    /// @tparam Callback
    /// @param cb
    template <typename Callback>
    auto &add_callback(Callback &&cb) {
        size_t idx = 0;
        for (auto &w : jobs) {
            w = [w = std::move(w), cb, idx]() mutable { // copy the callback
                w();
                if constexpr (std::is_invocable_v<Callback>) {
                    cb();
                } else if constexpr (std::is_invocable_v<Callback, size_t>) {
                    cb(idx);
                } else {
                    static_assert(false, "Callback must be invocable with zero or one size_t argument");
                }
            };
            idx++;
        }
        return *this;
    }
    template <typename Callback>
    auto &add_finish_callback(Callback &&cb) {
        std::shared_ptr<std::atomic<size_t>> n_jobs = std::make_shared<std::atomic<size_t>>(jobs.size());
        return add_callback([n_jobs, cb = std::forward<Callback>(cb)]() mutable {
            if (--(*n_jobs) == 0) {
                cb();
            }
        });
    }
};

struct task {
    using artifact_dir_ptr = std::shared_ptr<std::string>;
    std::string func_name;
    using in_arg_list_t = var_list;
    in_arg_list_t sx_inputs;
    cs::SX sx_output;
    std::vector<cs::SX> value_outputs; ///< optional independent value outputs
    bool gen_eval = true;
    bool gen_jacobian = false;
    bool gen_hessian = false;
    std::vector<cs::SX> jac_outputs; ///< for multiple outputs
    std::vector<std::pair<expr_handle, cs::SX>> ext_jac;
    std::vector<std::tuple<expr_handle, expr_handle, cs::SX>> ext_hess;
    std::vector<sp_info> *jac_sp = nullptr;                ///< optional jacobian sparsity pattern
    std::vector<std::vector<sp_info>> *hess_sp = nullptr; ///< optional hessian sparsity pattern
    std::vector<indexed_sp_info> *hess_panels = nullptr;
    std::string output_dir = "gen";
    bool force_recompile = false;
    bool check_jac_ad = false; ///< check if jacobian is correct by comparing with ad
    bool append_value = false;
    bool append_jac = false;
    cs::SX weight_gn;                ///< weight for gauss-newton hessian
    bool gauss_newton = false;       ///< use gauss-newton hessian if true
    bool keep_generated_src = false; ///< keep generated files
    std::string eval_compile_flag = "-O3 -DNDEBUG -march=native";
    std::string jac_compile_flag = "-O3 -DNDEBUG -march=native";
    std::string hess_compile_flag = "-O3 -DNDEBUG -march=native";
    std::string prefix = "";
    bool verbose = false; // verbose output

    // Resolved after source generation.  Each callback loads its exact
    // content-addressed library rather than a mutable name-only cache entry.
    artifact_dir_ptr eval_artifact_dir;
    artifact_dir_ptr jac_artifact_dir;
    artifact_dir_ptr hess_artifact_dir;
    artifact_dir_ptr hess_panel_artifact_dir;

    struct noncopyable_task : std::unique_ptr<task> {
        using base = std::unique_ptr<task>;
        using base::base;
        noncopyable_task(const noncopyable_task &rhs) : base(nullptr) {
            if (static_cast<const base &>(rhs))
                throw std::runtime_error("noncopyable_task cannot be copied");
        }
        noncopyable_task(noncopyable_task &&) = default;
    } extra_task = nullptr; // extra task to run after this task

    void configure(const codegen_context &context) {
        output_dir = context.output_dir().string();
        eval_compile_flag = jac_compile_flag = hess_compile_flag =
            "-O" + std::to_string(context.optimization_level()) + " -DNDEBUG -march=native";
        if (extra_task)
            extra_task->configure(context);
    }

    void finalize(job_list &jobs);
};

// Public entry point to start code generation
job_list generate_and_compile(task &_task);

// // Waits for all compilation threads to finish
// void wait_until_generated();
/**
 * @brief Code generation helper for functions
 *
 */
struct server final {
    static auto &get() {
        static server instance; ///< static instance of the codegen helper
        return instance;
    } ///< get the singleton instance
    static void add_job(utils::cs_codegen::job_list &&w) {
        auto &instance = get();
        std::lock_guard<std::mutex> lock(instance.queue_mtx_);
        instance.job_buffer_.add(std::move(w));
        instance.queue_cv_.notify_one();
    } ///< add a job to the codegen worker
    static void add_job(utils::cs_codegen::job_list::job_type &&w) {
        add_job(utils::cs_codegen::job_list{.jobs = {std::move(w)}});
    }

  private:
    std::mutex queue_mtx_;             //, terminate_mtx_;
    std::condition_variable queue_cv_; //, terminate_cv_;
    utils::cs_codegen::job_list job_buffer_;
    bool terminated_ = false; ///< flag to terminate the server thread
    std::thread daemon_;

    server() {
        daemon_ = std::thread([this]() {
            routine(); ///< start the server thread
        });
    }
    ~server() {
        {
            std::lock_guard<std::mutex> lock(queue_mtx_);
            terminated_ = true;     ///< set the termination flag
            queue_cv_.notify_one(); ///< notify the server to terminate
        }
        if (daemon_.joinable()) {
            daemon_.join();
        }
    } ///< destructor to clean up the server thread
    /// daemon to wait for codegen jobs
    void routine();
};

}; // namespace cs_codegen
} // namespace utils
} // namespace moto

#endif // MOTO_UTILS_CODEGEN_HPP
