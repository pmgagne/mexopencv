/**
 * @file MxObjectRegistry.hpp
 * @brief Small per-MEX object registry with balanced mexLock/mexUnlock
 *
 * Each MEX translation unit owns its registries. Two separately linked MEX
 * files never share a registry, which is the correct model for persistent
 * handles: a pointer must not escape into a module that can be unloaded.
 *
 * Locking invariant: one mexLock per live handle. add() locks after a
 * successful insertion, erase() unlocks after a successful removal. Failed
 * creation, unknown ids and double deletion never change the lock count.
 * A registry with live handles keeps its module locked on purpose; there is
 * no mexAtExit hook forcing unload.
 */
#ifndef MXOBJECTREGISTRY_HPP
#define MXOBJECTREGISTRY_HPP

#include "MxArray.hpp"
#include <limits>
#include <map>
#include <memory>
#include <string>

/** Per-MEX registry of cv::Ptr objects identified by a public int handle. */
template <typename T>
class MxObjectRegistry
{
  public:
    /// Stored pointer type.
    typedef cv::Ptr<T> PtrType;

    /** Insert an object and create its handle.
     * @param obj non-empty object pointer.
     * @param typeName type name used in error messages.
     * @return newly allocated public id.
     *
     * Rejects null pointers before insertion and locks the module only after
     * the object is stored.
     */
    int add(const PtrType& obj, const char *typeName = "object")
    {
        if (obj.empty())
            mexErrMsgIdAndTxt("mexopencv:error",
                "Failed to create %s", typeName);
        if (last_id_ == std::numeric_limits<int>::max())
            mexErrMsgIdAndTxt("mexopencv:error",
                "%s id space exhausted", typeName);
        const int id = ++last_id_;
        objects_[id] = obj;
        mexLock();  // one lock per live handle
        return id;
    }

    /** Look up an existing object without inserting an empty entry.
     * @param id public handle.
     * @param typeName type name used in error messages.
     * @return stored pointer.
     */
    PtrType get(int id, const char *typeName = "object") const
    {
        typename std::map<int, PtrType>::const_iterator it =
            objects_.find(id);
        if (it == objects_.end() || it->second.empty())
            mexErrMsgIdAndTxt("mexopencv:error",
                "%s not found id=%d", typeName, id);
        return it->second;
    }

    /** Replace the object behind an existing handle.
     * @param id public handle.
     * @param obj non-empty replacement pointer.
     * @param typeName type name used in error messages.
     *
     * A failed replacement (empty pointer or unknown id) leaves the previous
     * object in place; the lock count is unchanged because the handle remains
     * live.
     */
    void replace(int id, const PtrType& obj, const char *typeName = "object")
    {
        if (obj.empty())
            mexErrMsgIdAndTxt("mexopencv:error",
                "Failed to replace %s id=%d", typeName, id);
        typename std::map<int, PtrType>::iterator it = objects_.find(id);
        if (it == objects_.end())
            mexErrMsgIdAndTxt("mexopencv:error",
                "%s not found id=%d", typeName, id);
        it->second = obj;
    }

    /** Check whether a handle exists and has a non-empty object.
     * @param id public handle.
     * @return true when the handle is usable.
     */
    bool contains(int id) const
    {
        typename std::map<int, PtrType>::const_iterator it =
            objects_.find(id);
        return it != objects_.end() && !it->second.empty();
    }

    /** Remove an object and release exactly one module lock.
     * @param id public handle.
     * @param typeName type name used in error messages.
     *
     * Unknown ids (including an already-deleted handle) raise a controlled
     * error and do not change the lock count.
     */
    void erase(int id, const char *typeName = "object")
    {
        typename std::map<int, PtrType>::iterator it = objects_.find(id);
        if (it == objects_.end())
            mexErrMsgIdAndTxt("mexopencv:error",
                "%s not found id=%d", typeName, id);
        objects_.erase(it);
        mexUnlock();  // one lock per live handle
    }

    /** Check the stored object type without throwing.
     * @param id public handle.
     * @return true when the handle exists and can be cast to U.
     */
    template <typename U>
    bool isType(int id) const
    {
        typename std::map<int, PtrType>::const_iterator it =
            objects_.find(id);
        if (it == objects_.end() || it->second.empty())
            return false;
        return !it->second.template dynamicCast<U>().empty();
    }

    /** Look up and checked-cast an object.
     * @param id public handle.
     * @param typeName type name used in error messages.
     * @return pointer cast to U.
     */
    template <typename U>
    cv::Ptr<U> getAs(int id, const char *typeName = "object") const
    {
        PtrType obj = get(id, typeName);
        cv::Ptr<U> cast = obj.template dynamicCast<U>();
        if (cast.empty())
            mexErrMsgIdAndTxt("mexopencv:error",
                "%s id=%d has an unexpected type", typeName, id);
        return cast;
    }

    /** Number of live handles (for tests and diagnostics). */
    size_t size() const { return objects_.size(); }

  private:
    std::map<int, PtrType> objects_;
    int last_id_ = 0;
};

/** Per-MEX registry sharing one int id space between several object types.
 *
 * Designed for wrappers such as Odometry, Volume and Reg where settings,
 * frames, maps and mappers are distinct C++ types but expose one common set
 * of public handles. Type tags are explicit ints chosen by the caller.
 * The locking invariant is the same as MxObjectRegistry: one mexLock per
 * live handle, never mixed with a registry-wide lock.
 */
class MxMultiObjectRegistry
{
  public:
    /** Insert an object under a caller-defined type tag.
     * @param type type tag.
     * @param obj non-empty object pointer.
     * @param typeName type name used in error messages.
     * @return newly allocated public id.
     */
    template <typename T>
    int add(int type, const cv::Ptr<T>& obj,
        const char *typeName = "object")
    {
        if (obj.empty())
            mexErrMsgIdAndTxt("mexopencv:error",
                "Failed to create %s", typeName);
        if (last_id_ == std::numeric_limits<int>::max())
            mexErrMsgIdAndTxt("mexopencv:error",
                "%s id space exhausted", typeName);
        const int id = ++last_id_;
        Entry entry;
        entry.type = type;
        entry.obj = std::static_pointer_cast<void>(
            std::shared_ptr<T>(obj));
        objects_[id] = entry;
        mexLock();  // one lock per live handle
        return id;
    }

    /** Look up a typed object without inserting an empty entry.
     * @param id public handle.
     * @param type expected type tag.
     * @param typeName type name used in error messages.
     * @return stored pointer cast to T.
     */
    template <typename T>
    cv::Ptr<T> get(int id, int type, const char *typeName = "object") const
    {
        std::map<int, Entry>::const_iterator it = objects_.find(id);
        if (it == objects_.end())
            mexErrMsgIdAndTxt("mexopencv:error",
                "%s not found id=%d", typeName, id);
        if (it->second.type != type)
            mexErrMsgIdAndTxt("mexopencv:error",
                "%s id=%d has an unexpected type", typeName, id);
        std::shared_ptr<T> ptr =
            std::static_pointer_cast<T>(it->second.obj);
        if (!ptr)
            mexErrMsgIdAndTxt("mexopencv:error",
                "%s not found id=%d", typeName, id);
        return cv::Ptr<T>(ptr);
    }

    /** Replace an object behind an existing handle and matching type tag.
     * @param id public handle.
     * @param type expected type tag.
     * @param obj non-empty replacement object.
     * @param typeName type name used in error messages.
     *
     * A failed replacement leaves the previous object and the lock count
     * untouched.
     */
    template <typename T>
    void replace(int id, int type, const cv::Ptr<T>& obj,
        const char *typeName = "object")
    {
        if (obj.empty())
            mexErrMsgIdAndTxt("mexopencv:error",
                "Failed to replace %s id=%d", typeName, id);
        std::map<int, Entry>::iterator it = objects_.find(id);
        if (it == objects_.end())
            mexErrMsgIdAndTxt("mexopencv:error",
                "%s not found id=%d", typeName, id);
        if (it->second.type != type)
            mexErrMsgIdAndTxt("mexopencv:error",
                "%s id=%d has an unexpected type", typeName, id);
        it->second.obj = std::static_pointer_cast<void>(
            std::shared_ptr<T>(obj));
    }

    /** Remove a handle and release exactly one module lock.
     * @param id public handle.
     * @param typeName type name used in error messages.
     */
    void erase(int id, const char *typeName = "object")
    {
        std::map<int, Entry>::iterator it = objects_.find(id);
        if (it == objects_.end())
            mexErrMsgIdAndTxt("mexopencv:error",
                "%s not found id=%d", typeName, id);
        objects_.erase(it);
        mexUnlock();  // one lock per live handle
    }

    /** Check whether a handle exists.
     * @param id public handle.
     * @return true when registered.
     */
    bool contains(int id) const
    {
        return objects_.find(id) != objects_.end();
    }

    /** Return a handle's type tag, or -1 when unknown. */
    int typeOf(int id) const
    {
        std::map<int, Entry>::const_iterator it = objects_.find(id);
        return (it == objects_.end()) ? -1 : it->second.type;
    }

    /** Number of live handles. */
    size_t size() const { return objects_.size(); }

  private:
    struct Entry {
        int type;
        std::shared_ptr<void> obj;
    };
    std::map<int, Entry> objects_;
    int last_id_ = 0;
};

#endif // MXOBJECTREGISTRY_HPP