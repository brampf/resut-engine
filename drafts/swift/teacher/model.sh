# Sourced by the three evidence commands. The manifest binds both models.
root=build/teacher
case "${RESUT_TEACHER_MODEL:-flux2-klein-4b}" in
  flux2-klein-4b) steps="00 02 03" ;;
  z-image-turbo) steps="00 04 07 08"; root=$root/z-image-turbo ;;
  *) echo "unknown teacher model" >&2; exit 2 ;;
esac
stages="text_encoder vae_decode"
for i in $steps; do stages="$stages scheduler_$i denoiser_$i"; done
