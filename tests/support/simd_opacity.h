// Exercise all masks on a full leaf and the repeated tail lanes of partial
// leaves. Equal-depth triangles make the winning primitive observable.
template<class Acc, class F, class Vertex> void opacity_rays() {
    using R = typename Acc::Base::Ray;
    using V = typename R::Vec3;
    for (int count : {1,2,3,4}) {
        Vertex vertices[12]{};
        for (int i=0;i<count;++i) {
            vertices[3*i+1].x=1;
            vertices[3*i+2].y=1;
        }
        // Complementary triangles have identical bounds but different
        // active lanes on either side of the diagonal.
        if (count==2) {
            vertices[3].x=vertices[3].y=vertices[4].y=vertices[5].x=1;
            vertices[4].x=vertices[5].y=0;
        }
        Acc tree;
        tree.settings.enableThreading=false;
        tree.settings.useSIMDifavailable=false;
        tree.Build(vertices,count);
        for (uint32_t n : {1,2,3,4,5,6,7,8,16,31,32,33,127,256}) {
            const uint32_t stride=(n*n+31)/32;
            std::vector<uint32_t> words(count*stride+(2*n+32)/32);
            for (uint32_t mask=0;mask<=16;++mask) {
                for (uint32_t j=0;j<words.size();++j) {
                    // Last words cover shared edges of the final primitive.
                    const bool enabled=(mask >> (j/stride)) & 1;
                    words[j]=mask==16 ? 0x5a3c9741u ^ (j*0x9e3779b9u) : (enabled ? 0xffffffffu : 0);
                }
                tree.SetOpacityMicroMaps(words.data(),n);
                const F e=F(n/2)/F(n);
                for (F x : {F(0),F(.125),F(.5),F(1),e,std::nextafter(e,F(0)),std::nextafter(e,F(1))})
                for (F y : {F(0),F(.125),F(1)-x})
                for (int side : {-1,1}) {
                    R ray(V(x,y,F(side)),V(F(-0.),0,F(-side)),F(2));
                    ray.hit.u=F(-.25); ray.hit.v=F(.75);
                    ray.hit.prim=901; ray.hit.inst=123;
                    ray.instIdx=7;
                    emit(uint8_t(tree.IsOccluded(ray)));
                    emit(int32_t(tree.Intersect(ray)));
                    emit(ray.hit.t); emit(ray.hit.u); emit(ray.hit.v);
                    emit(ray.hit.prim); emit(ray.hit.inst);
                }
            }
        }
    }
}

static void compare_opacity() {
    opacity_rays<BVH4_Double,double,bvhdbl3>();
    opacity_rays<BVH4_CPU,float,bvhvec4>();
    opacity_rays<BVH8_CPU,float,bvhvec4>();
}
