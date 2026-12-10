#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    double score;
    int32_t index;
    int32_t lexical_rank;
} Entry;

typedef struct {
    double iou;
    int32_t query_offset;
    int32_t candidate_offset;
} Edge;

static int edge_compare(const void *left_raw, const void *right_raw) {
    const Edge *left = (const Edge *)left_raw;
    const Edge *right = (const Edge *)right_raw;
    if (left->iou > right->iou) return -1;
    if (left->iou < right->iou) return 1;
    if (left->query_offset < right->query_offset) return -1;
    if (left->query_offset > right->query_offset) return 1;
    if (left->candidate_offset < right->candidate_offset) return -1;
    if (left->candidate_offset > right->candidate_offset) return 1;
    return 0;
}

static int entry_compare(const void *left_raw, const void *right_raw) {
    const Entry *left = (const Entry *)left_raw;
    const Entry *right = (const Entry *)right_raw;
    if (left->score > right->score) return -1;
    if (left->score < right->score) return 1;
    if (left->lexical_rank < right->lexical_rank) return -1;
    if (left->lexical_rank > right->lexical_rank) return 1;
    return 0;
}

static int is_worse(const Entry *left, const Entry *right) {
    return left->score < right->score ||
           (left->score == right->score && left->lexical_rank > right->lexical_rank);
}

static int is_better(const Entry *left, const Entry *right) {
    return left->score > right->score ||
           (left->score == right->score && left->lexical_rank < right->lexical_rank);
}

static void sift_up(Entry *heap, int32_t offset) {
    while (offset > 0) {
        int32_t parent = (offset - 1) / 2;
        if (!is_worse(&heap[offset], &heap[parent])) break;
        Entry temporary = heap[offset];
        heap[offset] = heap[parent];
        heap[parent] = temporary;
        offset = parent;
    }
}

static void sift_down(Entry *heap, int32_t size, int32_t offset) {
    while (1) {
        int32_t left = 2 * offset + 1;
        int32_t right = left + 1;
        int32_t worst = offset;
        if (left < size && is_worse(&heap[left], &heap[worst])) worst = left;
        if (right < size && is_worse(&heap[right], &heap[worst])) worst = right;
        if (worst == offset) break;
        Entry temporary = heap[offset];
        heap[offset] = heap[worst];
        heap[worst] = temporary;
        offset = worst;
    }
}

static void maybe_add(
    Entry *heap,
    int32_t *size,
    int32_t limit,
    double score,
    int32_t index,
    int32_t lexical_rank
) {
    Entry candidate = {score, index, lexical_rank};
    if (*size < limit) {
        heap[*size] = candidate;
        sift_up(heap, *size);
        *size += 1;
        return;
    }
    if (!is_better(&candidate, &heap[0])) return;
    heap[0] = candidate;
    sift_down(heap, *size, 0);
}

static double rectangle_iou(const double *first, const double *second) {
    double intersection_width = fmax(
        0.0,
        fmin(first[0] + first[2], second[0] + second[2]) -
        fmax(first[0], second[0])
    );
    double intersection_height = fmax(
        0.0,
        fmin(first[1] + first[3], second[1] + second[3]) -
        fmax(first[1], second[1])
    );
    double intersection = intersection_width * intersection_height;
    double union_area = first[2] * first[3] + second[2] * second[3] - intersection;
    return union_area > 0.0 ? intersection / union_area : 0.0;
}

static double greedy_layout(
    int32_t query,
    int32_t candidate,
    int32_t max_groups,
    const int32_t *group_counts,
    const int32_t *group_roles,
    const double *group_bboxes,
    Edge *edges,
    uint8_t *used_query,
    uint8_t *used_candidate
) {
    int32_t query_count = group_counts[query];
    int32_t candidate_count = group_counts[candidate];
    int64_t query_base = (int64_t)query * max_groups;
    int64_t candidate_base = (int64_t)candidate * max_groups;
    int32_t edge_count = 0;
    for (int32_t q = 0; q < query_count; ++q) {
        for (int32_t c = 0; c < candidate_count; ++c) {
            if (group_roles[query_base + q] != group_roles[candidate_base + c]) continue;
            double iou = rectangle_iou(
                group_bboxes + ((query_base + q) * 4),
                group_bboxes + ((candidate_base + c) * 4)
            );
            if (iou > 0.0) edges[edge_count++] = (Edge){iou, q, c};
        }
    }
    qsort(edges, edge_count, sizeof(Edge), edge_compare);
    memset(used_query, 0, (size_t)query_count);
    memset(used_candidate, 0, (size_t)candidate_count);
    double total = 0.0;
    for (int32_t offset = 0; offset < edge_count; ++offset) {
        Edge *edge = &edges[offset];
        if (used_query[edge->query_offset] || used_candidate[edge->candidate_offset]) {
            continue;
        }
        used_query[edge->query_offset] = 1;
        used_candidate[edge->candidate_offset] = 1;
        total += edge->iou;
    }
    int32_t denominator = query_count > candidate_count ? query_count : candidate_count;
    return total / denominator;
}

static double matrix_iou(
    int32_t row,
    int32_t column,
    int transpose,
    int64_t query_base,
    int64_t candidate_base,
    const int32_t *group_roles,
    const double *group_bboxes
) {
    int32_t q = transpose ? column : row;
    int32_t c = transpose ? row : column;
    if (group_roles[query_base + q] != group_roles[candidate_base + c]) return 0.0;
    return rectangle_iou(
        group_bboxes + ((query_base + q) * 4),
        group_bboxes + ((candidate_base + c) * 4)
    );
}

static double exact_layout(
    int32_t query,
    int32_t candidate,
    int32_t max_groups,
    const int32_t *group_counts,
    const int32_t *group_roles,
    const double *group_bboxes,
    double *u,
    double *v,
    double *minimum,
    int32_t *p,
    int32_t *way,
    uint8_t *used
) {
    int32_t query_count = group_counts[query];
    int32_t candidate_count = group_counts[candidate];
    int transpose = query_count > candidate_count;
    int32_t rows = transpose ? candidate_count : query_count;
    int32_t columns = transpose ? query_count : candidate_count;
    int64_t query_base = (int64_t)query * max_groups;
    int64_t candidate_base = (int64_t)candidate * max_groups;
    memset(u, 0, (size_t)(rows + 1) * sizeof(double));
    memset(v, 0, (size_t)(columns + 1) * sizeof(double));
    memset(p, 0, (size_t)(columns + 1) * sizeof(int32_t));
    memset(way, 0, (size_t)(columns + 1) * sizeof(int32_t));
    for (int32_t row = 1; row <= rows; ++row) {
        p[0] = row;
        for (int32_t column = 0; column <= columns; ++column) {
            minimum[column] = INFINITY;
            used[column] = 0;
        }
        int32_t column0 = 0;
        do {
            used[column0] = 1;
            int32_t row0 = p[column0];
            double delta = INFINITY;
            int32_t column1 = 0;
            for (int32_t column = 1; column <= columns; ++column) {
                if (used[column]) continue;
                double current = 1.0 - matrix_iou(
                    row0 - 1,
                    column - 1,
                    transpose,
                    query_base,
                    candidate_base,
                    group_roles,
                    group_bboxes
                ) - u[row0] - v[column];
                if (current < minimum[column]) {
                    minimum[column] = current;
                    way[column] = column0;
                }
                if (minimum[column] < delta) {
                    delta = minimum[column];
                    column1 = column;
                }
            }
            for (int32_t column = 0; column <= columns; ++column) {
                if (used[column]) {
                    u[p[column]] += delta;
                    v[column] -= delta;
                } else {
                    minimum[column] -= delta;
                }
            }
            column0 = column1;
        } while (p[column0] != 0);
        do {
            int32_t column1 = way[column0];
            p[column0] = p[column1];
            column0 = column1;
        } while (column0 != 0);
    }
    double total = 0.0;
    for (int32_t column = 1; column <= columns; ++column) {
        if (p[column] == 0) continue;
        total += matrix_iou(
            p[column] - 1,
            column - 1,
            transpose,
            query_base,
            candidate_base,
            group_roles,
            group_bboxes
        );
    }
    int32_t denominator = query_count > candidate_count ? query_count : candidate_count;
    return total / denominator;
}

static double word_image_score(
    int32_t query,
    int32_t candidate,
    const int32_t *word_counts,
    const int32_t *image_counts
) {
    int32_t q_total = word_counts[query] + image_counts[query];
    int32_t c_total = word_counts[candidate] + image_counts[candidate];
    int32_t denominator = q_total > c_total ? q_total : c_total;
    if (denominator == 0) return 0.0;
    int32_t words = word_counts[query] < word_counts[candidate]
        ? word_counts[query] : word_counts[candidate];
    int32_t image = image_counts[query] < image_counts[candidate]
        ? image_counts[query] : image_counts[candidate];
    return (double)(words + image) / denominator;
}

static double canvas_score(
    int32_t query,
    int32_t candidate,
    const double *canvas_aspects
) {
    return fmin(canvas_aspects[query], canvas_aspects[candidate]) /
           fmax(canvas_aspects[query], canvas_aspects[candidate]);
}

int rank_stage1_v2_batch(
    int32_t design_count,
    int32_t max_groups,
    const int32_t *query_indices,
    int32_t query_count,
    const int32_t *lexical_ranks,
    const int32_t *word_counts,
    const int32_t *image_counts,
    const int32_t *group_counts,
    const int32_t *group_roles,
    const double *group_bboxes,
    const double *canvas_aspects,
    int32_t stage_one_limit,
    int32_t *output_indices,
    double *output_scores
) {
    if (
        design_count <= 1 || max_groups <= 0 || query_count <= 0 ||
        stage_one_limit <= 0 || stage_one_limit >= design_count
    ) return 1;
    int allocation_failed = 0;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t query_position = 0; query_position < query_count; ++query_position) {
        int32_t query = query_indices[query_position];
        Entry *heap = calloc((size_t)stage_one_limit, sizeof(Entry));
        Edge *edges = malloc((size_t)max_groups * max_groups * sizeof(Edge));
        uint8_t *used_query = malloc((size_t)max_groups);
        uint8_t *used_candidate = malloc((size_t)max_groups);
        double *u = malloc((size_t)(max_groups + 1) * sizeof(double));
        double *v = malloc((size_t)(max_groups + 1) * sizeof(double));
        double *minimum = malloc((size_t)(max_groups + 1) * sizeof(double));
        int32_t *p = malloc((size_t)(max_groups + 1) * sizeof(int32_t));
        int32_t *way = malloc((size_t)(max_groups + 1) * sizeof(int32_t));
        uint8_t *used = malloc((size_t)(max_groups + 1));
        if (!heap || !edges || !used_query || !used_candidate || !u || !v ||
            !minimum || !p || !way || !used) {
            #pragma omp atomic write
            allocation_failed = 1;
            free(heap); free(edges); free(used_query); free(used_candidate);
            free(u); free(v); free(minimum); free(p); free(way); free(used);
            continue;
        }
        int32_t heap_size = 0;
        for (int32_t candidate = 0; candidate < design_count; ++candidate) {
            if (candidate == query) continue;
            double score = (
                greedy_layout(
                    query, candidate, max_groups, group_counts, group_roles, group_bboxes,
                    edges, used_query, used_candidate
                ) * 0.10 +
                canvas_score(query, candidate, canvas_aspects) * 0.45 +
                word_image_score(query, candidate, word_counts, image_counts) * 0.45
            );
            maybe_add(
                heap, &heap_size, stage_one_limit, score, candidate,
                lexical_ranks[candidate]
            );
        }
        qsort(heap, heap_size, sizeof(Entry), entry_compare);
        for (int32_t offset = 0; offset < heap_size; ++offset) {
            int32_t candidate = heap[offset].index;
            heap[offset].score = (
                exact_layout(
                    query, candidate, max_groups, group_counts, group_roles, group_bboxes,
                    u, v, minimum, p, way, used
                ) * 0.10 +
                canvas_score(query, candidate, canvas_aspects) * 0.45 +
                word_image_score(query, candidate, word_counts, image_counts) * 0.45
            );
        }
        qsort(heap, heap_size, sizeof(Entry), entry_compare);
        int64_t output_base = (int64_t)query_position * stage_one_limit;
        for (int32_t rank = 0; rank < stage_one_limit; ++rank) {
            output_indices[output_base + rank] = heap[rank].index;
            output_scores[output_base + rank] = heap[rank].score;
        }
        free(heap); free(edges); free(used_query); free(used_candidate);
        free(u); free(v); free(minimum); free(p); free(way); free(used);
    }
    return allocation_failed ? 2 : 0;
}
