# 실제 Top-5 reference 검색 수식

이 문서는 `metric.py`, `ranker.c`, `dedup.py`, `references.py`에 적용된
**현재 실행 규칙**이다. 저장된 group-role/region 예측을 query로, V2 train
pool을 candidate로 사용한다. GT element bbox는 이 점수에 넣지 않는다.

## 1. 입력 좌표와 수량

각 group의 pixel 좌표 `(left, top, width, height)`는 해당 디자인의
canvas `width`, `height`로 나누어 정규화한다. Query group region은
canvas 경계로 clip하고 audit에 기록한다. Train-pool group region이
canvas 밖이면 오류로 처리한다. Canvas 비율은

$$a_d = \frac{\mathrm{canvas\ width}_d}{\mathrm{canvas\ height}_d}.$$

$W_d$는 모든 text element의 **단어 수 합**, $I_d$는 image element
수다. 단어는 대소문자를 유지하는 Unicode `\w+` 토큰으로 센다.
Text element 개수, role histogram, local-kind는 별도 점수 항이 아니다.

## 2. 세 가지 유사도

Query/candidate의 group 집합을 $G_q,G_c$라 하고, group $i$의 role과
정규화 region을 $r_i,b_i$라 한다. 서로 다른 role의 matching edge는
가중치 0이다. $\Pi_{q,c}$는 일대일 group matching의 집합이다.

$$
S_{\mathrm{role\text{-}IoU}}(q,c)
= \frac{1}{\max(|G_q|,|G_c|)}
\max_{\pi\in\Pi_{q,c}}
\sum_{(i,j)\in\pi}
\mathbf{1}[r_i=r_j] \operatorname{IoU}(b_i,b_j).
$$

최대합은 exact Hungarian assignment로 구한다. 매칭되지 않은 group도
분모에 반영된다. 두 디자인 모두 group이 하나 이상이어야 한다.

$$
S_{\mathrm{canvas}}(q,c)
=\frac{\min(a_q,a_c)}{\max(a_q,a_c)}.
$$

$$
S_{\mathrm{word/image}}(q,c)
=\frac{\min(W_q,W_c)+\min(I_q,I_c)}
{\max(W_q+I_q,\,W_c+I_c)}.
$$

마지막 분모가 0, 즉 양쪽 모두 단어와 이미지가 없으면
$S_{\mathrm{word/image}}=0$으로 둔다.

## 3. 최종 점수와 정렬

$$
\boxed{S(q,c)=0.10S_{\mathrm{role\text{-}IoU}}(q,c)
+0.45S_{\mathrm{canvas}}(q,c)
+0.45S_{\mathrm{word/image}}(q,c)}
$$

모든 train candidate를 exact 점수 내림차순으로 정렬한다. **동점이면
`design_id` 문자열 오름차순**이다. 이 bundle은 Top-200 shortlist가
아닌 **전체 train pool**을 rerank한다. `ranker.c`의 결과로 선택된
5개의 점수는 `metric.py`로 다시 계산해 일치 여부를 확인한다.

## 4. 별도 선택 규칙: 단어 중복제거

디자인 $d$의 모든 text element에서 추출한 단어 multiset을 $T_d$라
하고, 단어 $t$의 출현 횟수를 $n_d(t)$라 한다.

$$
D(u,v)=\begin{cases}
\displaystyle\frac{\sum_t\min(n_u(t),n_v(t))}
{\max(|T_u|,|T_v|)}, & \max(|T_u|,|T_v|)>0,\\
0, & \text{otherwise}.
\end{cases}
$$

점수순 candidate를 순회하며 query 자신을 제외한다. Candidate가
query 또는 이미 선택된 reference 중 **하나라도** $D\ge0.7$이면
제외한다. 통과한 첫 5개를 출력한다. 5개가 부족하면 실패하며 중복을
허용해 채우지 않는다. 이 중복제거는 retrieval 점수의
$S_{\mathrm{word/image}}$와 다른 규칙이다.
