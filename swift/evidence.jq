# Reject absent measurements, overflow (including jq's saturated infinity) and stale decisions.
def magnitude: type=="number" and isfinite and .>=0 and .<1e300;
def metrics: [.rmse,.cosine_distance,.max_absolute,.max_channel_relative_l2,.p99_channel_relative_l2] | all(magnitude);
def distances: metrics and (.mean_absolute|magnitude);
def comparison($limits):
  . as $r | .pass==true and (.swift|distances) and (.rust|distances) and
  ($limits==false or (($limits|metrics) and (.gate_b_limits|metrics) and (.gate_b_limits|map_values(. * 1))==($limits|map_values(. * 1)))) and
  all("rmse","cosine_distance","mean_absolute";
    . as $k | $r.swift[$k] <= $r.rust[$k] or
    ($limits!=false and (if $limits[$k]==null then $k=="mean_absolute"
                         else $r.swift[$k] <= $limits[$k]/1000 end)));
def sha: type=="string" and test("^[0-9a-f]{64}$");
def jobs($n;$hash):
  $n>0 and map(.job)==[range(1;$n+1)] and ($hash|sha) and
  (map([.pixel_sha256,.initial_noise_sha256])|unique|length)==1 and
  all(.[]; .error==null and .png_sha256==$hash and (.pixel_sha256|sha) and
      (.initial_noise_sha256|sha) and (.total_wall_ms|magnitude and .>0));
def calibrated($mode):
  .flux_strict_fallback==0 and
  (.flux_operand_gain | magnitude and
   (if $mode=="corrected" then .>0 and ((1/.-1)|fabs)<0.002 and
     (.<=0.9999999403953552 or .>=1.0000001192092896)
    else .==1 end));
