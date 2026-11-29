#include "marvin_bridge.cpp"
extern "C" int diag_plane(void *handle, int side, const double *q, double *out) noexcept {
 try {
  auto *a=static_cast<MarvinKinematicsAdapter *>(handle);
  const auto p=a->fk_nsp(arm(side),Eigen::Map<const JointVector>(q));
  if (!p.success) return 1;
  Eigen::Map<Eigen::Vector3d> vec(out); vec=p.direction;
  return 0;
 } catch (...) {return 2;}
}
extern "C" int diag_solve(void *handle,int side,const double *goal,const double *seed,
                          const double *direction,double angle,int mode,double *out) noexcept {
 try {
  auto *a=static_cast<MarvinKinematicsAdapter *>(handle);
  const Transform target{Eigen::Map<const RowMajorPose>(goal)};
  const JointVector start=Eigen::Map<const JointVector>(seed);
  const Eigen::Vector3d dir=Eigen::Map<const Eigen::Vector3d>(direction);
  auto ik=mode==0 ? a->ik_nsp_angle(arm(side),target,start,dir,angle) :
                    a->ik(arm(side),target,start);
  if (!ik.success) {last_error=ik.reason; return 1;}
  Eigen::Map<JointVector> q(out); q=ik.joints;
  const auto valid=a->validate_joints(arm(side),ik.joints);
  if (!valid.success) {last_error=valid.reason; return 2;}
  return 0;
 } catch (...) {return 3;}
}

